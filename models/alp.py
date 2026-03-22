"""
Affinity-guided Label Propagation (ALP) module.

Propagates scribble annotations to unlabeled pixels using feature affinity.
Operates at 1/4 resolution for efficiency. The propagated labels are then
fused with model predictions using confidence weighting from UEM.

Pipeline:
    1. Compute pairwise affinity matrix from encoder features (L2-normalized)
    2. Propagate known scribble labels via multi-step affinity walk
    3. Upsample to full resolution
    4. Fuse with model prediction using confidence-capped weighting
"""

import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class AffinityLabelPropagation(nn.Module):
    """Label propagation using feature affinity and confidence weighting.

    Args:
        temperature: Softmax temperature for affinity sharpening (lower = sharper).
        num_classes: Number of segmentation classes.
        ignore_index: Label for unlabeled pixels.
        propagation_steps: Number of graph walk steps for label diffusion.
        conf_cap: Maximum confidence value used in fusion (ensures propagation
                  always contributes at least (1 - conf_cap) weight).
    """

    def __init__(
        self,
        temperature: float = 0.1,
        num_classes: int = 17,
        ignore_index: int = 255,
        propagation_steps: int = 3,
        conf_cap: float = 0.7,
    ):
        super().__init__()
        self.temperature = temperature
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.propagation_steps = propagation_steps
        self.conf_cap = conf_cap
        self._debug_counter = 0

    def forward(
        self,
        features: torch.Tensor,
        scribble_labels: torch.Tensor,
        model_pred: torch.Tensor,
        confidence: torch.Tensor,
    ) -> torch.Tensor:
        """Propagate scribble labels and fuse with model prediction.

        Args:
            features: Encoder mid-level features [B, C, h, w] at 1/4 resolution.
            scribble_labels: Scribble annotation [B, H, W] with ignore_index for unlabeled.
            model_pred: Averaged softmax prediction [B, num_classes, H, W].
            confidence: Per-pixel confidence from UEM [B, H, W].

        Returns:
            Refined pseudo-labels [B, num_classes, H, W] (soft probability map).
        """
        B, C, h, w = features.shape
        _, _, H, W = model_pred.shape

        # Subsample features to at most alp_size×alp_size to limit A=[B,N,N] memory.
        # 32×32→32MB, 48×48→72MB, 64×64→536MB. 48×48 balances resolution vs memory.
        alp_size = min(h, w, 48)
        if h != alp_size or w != alp_size:
            features = F.adaptive_avg_pool2d(features, (alp_size, alp_size))
            h, w = alp_size, alp_size
        N = h * w

        # Dilate tiny-organ scribbles before downsampling so they survive at ALP resolution.
        # Esophagus/adrenal are 3-8px at 256×256; nearest-neighbour to 48×48 often wipes them.
        # max_pool2d with kernel=9 expands each scribble pixel by 4px in each direction,
        # guaranteeing presence at 48×48 (256/48 ≈ 5.3× scale).  We only fill ignore_index
        # pixels so that nearby organ boundaries are not overwritten.
        TINY_ORGANS = [7, 12]  # esophagus, adrenal
        scr_for_alp = scribble_labels.clone()
        for oid in TINY_ORGANS:
            oid_mask = (scr_for_alp == oid).float().unsqueeze(1)  # [B,1,H,W]
            if oid_mask.sum() > 0:
                dilated = F.max_pool2d(oid_mask, kernel_size=9, stride=1, padding=4)
                fill = (dilated.squeeze(1) > 0) & (scr_for_alp == self.ignore_index)
                scr_for_alp[fill] = oid

        # Downsample scribble to ALP resolution
        scribble_down = F.interpolate(
            scr_for_alp.unsqueeze(1).float(),
            size=(h, w),
            mode='nearest',
        ).squeeze(1).long()  # [B, h, w]

        # Convert scribble to one-hot at feature resolution
        scribble_onehot = self._to_onehot(scribble_down, h, w)  # [B, num_classes, h, w]

        # Always use float32 for affinity and propagation to prevent fp16 underflow.
        # Under AMP, encoder features may be fp16; multi-step bmm on sparse scribble
        # signals can underflow to zero, causing NaN in the subsequent normalization.
        feat_fp32 = features.float().reshape(B, C, N)
        F_norm = F.normalize(feat_fp32, dim=1)  # [B, C, N]
        A_raw = torch.bmm(F_norm.transpose(1, 2), F_norm)  # [B, N, N] cosine sim in [-1,1]
        A = F.softmax(A_raw / self.temperature, dim=-1)  # fp32

        # Occasional diagnostic print to detect affinity matrix degeneracy
        self._debug_counter += 1
        if self._debug_counter % 10000 == 1:
            with torch.no_grad():
                a_mean = A.mean().item()
                a_std = A.std().item()
                a_max = A.max().item()
                print(f"[ALP] affinity mean={a_mean:.6f} std={a_std:.6f} max={a_max:.4f} "
                      f"(uniform_baseline={1.0/N:.6f})")

        # Multi-step label propagation in fp32 (prevents underflow with sparse scribbles)
        scribble_flat = scribble_onehot.reshape(B, self.num_classes, N).float()
        propagated = scribble_flat
        for _ in range(self.propagation_steps):
            propagated = torch.bmm(propagated, A)  # [B, num_classes, N], fp32

        propagated = propagated.reshape(B, self.num_classes, h, w)

        # Detect pixels where NO scribble signal reached (all classes sum to ~0).
        # This happens when: (a) scribble was empty in this batch, or (b) tiny-organ
        # scribbles vanished after downsampling (e.g. esophagus at 32×32).
        # At these pixels ALP has nothing useful to say → mark them to use model_pred.
        prop_sum = propagated.sum(dim=1, keepdim=True)  # [B, 1, h, w]
        has_signal = (prop_sum > 1e-5).float()          # 1 where ALP has signal, 0 elsewhere

        # Normalize only where signal exists; leave zero-signal positions as-is
        propagated = propagated / prop_sum.clamp(min=1e-6)

        # Upsample to full resolution
        propagated = F.interpolate(
            propagated, size=(H, W), mode='bilinear', align_corners=False
        )
        has_signal_up = F.interpolate(
            has_signal, size=(H, W), mode='nearest'
        )  # [B, 1, H, W], 1 = ALP has signal

        # Cast model_pred to float32 and sanitize NaN/inf.
        model_pred_fp32 = model_pred.float().nan_to_num(nan=1.0 / self.num_classes, posinf=1.0, neginf=0.0)

        # Adrenal(12): ALP at 48×48 still unreliable for this tiny organ; use model pred.
        # Esophagus(7): restored to ALP propagation (scribble dilation above preserves signal).
        propagated[:, 12, :, :] = model_pred_fp32[:, 12, :, :]

        # Cap confidence so propagation contributes >= (1 - conf_cap) weight WHERE it has signal.
        # Where ALP has NO signal, always fall back 100% to model_pred.
        conf_capped = confidence.float().unsqueeze(1).clamp(max=self.conf_cap)  # [B, 1, H, W]
        alp_weight = (1.0 - conf_capped) * has_signal_up   # 0 where ALP has no signal
        model_weight = 1.0 - alp_weight
        final_pseudo = model_weight * model_pred_fp32 + alp_weight * propagated

        return final_pseudo

    def _to_onehot(self, scribble: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Convert scribble labels to one-hot encoding, ignoring unlabeled pixels.

        Args:
            scribble: [B, h, w] integer labels with ignore_index for unlabeled.

        Returns:
            [B, num_classes, h, w] one-hot tensor (zeros for unlabeled pixels).
        """
        B = scribble.shape[0]
        onehot = torch.zeros(B, self.num_classes, h, w,
                             device=scribble.device, dtype=torch.float32)

        valid_mask = (scribble != self.ignore_index)
        valid_labels = scribble.clone()
        valid_labels[~valid_mask] = 0

        onehot.scatter_(1, valid_labels.unsqueeze(1), 1.0)

        # Zero out positions where all pixels are unlabeled
        onehot *= valid_mask.unsqueeze(1).float()

        return onehot
