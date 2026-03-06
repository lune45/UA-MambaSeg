"""
Affinity-guided Label Propagation (ALP) module.

Propagates scribble annotations to unlabeled pixels using feature affinity.
Operates at 1/4 resolution for efficiency. The propagated labels are then
fused with model predictions using confidence weighting from UEM.

Pipeline:
    1. Compute pairwise affinity matrix from encoder features
    2. Propagate known scribble labels via affinity
    3. Upsample to full resolution
    4. Fuse with model prediction using confidence weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AffinityLabelPropagation(nn.Module):
    """Label propagation using feature affinity and confidence weighting.

    Args:
        temperature: Softmax temperature for affinity sharpening (lower = sharper).
        num_classes: Number of segmentation classes.
        ignore_index: Label for unlabeled pixels.
    """

    def __init__(
        self,
        temperature: float = 0.1,
        num_classes: int = 17,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.temperature = temperature
        self.num_classes = num_classes
        self.ignore_index = ignore_index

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
        N = h * w

        # Downsample scribble to feature resolution
        scribble_down = F.interpolate(
            scribble_labels.unsqueeze(1).float(),
            size=(h, w),
            mode='nearest',
        ).squeeze(1).long()  # [B, h, w]

        # Convert scribble to one-hot at feature resolution
        scribble_onehot = self._to_onehot(scribble_down, h, w)  # [B, num_classes, h, w]

        # Feature normalization and affinity
        F_norm = F.normalize(features.reshape(B, C, N), dim=1)  # [B, C, N]
        A = torch.bmm(F_norm.transpose(1, 2), F_norm)  # [B, N, N]
        A = F.softmax(A / self.temperature, dim=-1)

        # Propagate labels through affinity
        scribble_flat = scribble_onehot.reshape(B, self.num_classes, N).float()
        propagated = torch.bmm(scribble_flat, A)  # [B, num_classes, N]
        propagated = propagated.reshape(B, self.num_classes, h, w)

        # Normalize propagated labels
        prop_sum = propagated.sum(dim=1, keepdim=True).clamp(min=1e-8)
        propagated = propagated / prop_sum

        # Upsample to full resolution
        propagated = F.interpolate(
            propagated, size=(H, W), mode='bilinear', align_corners=False
        )

        # Confidence-weighted fusion
        conf = confidence.unsqueeze(1)  # [B, 1, H, W]
        final_pseudo = conf * model_pred + (1.0 - conf) * propagated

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
