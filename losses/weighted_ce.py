"""
Confidence-Weighted Cross-Entropy Loss for pseudo-label supervision.

Each pixel's loss is weighted by its confidence score from UEM.
Higher confidence → higher weight → more influence on training.
Supports per-class weighting to up-weight small/hard organs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedCrossEntropyLoss(nn.Module):
    """Cross-entropy loss weighted by per-pixel confidence.

    Args:
        num_classes: Number of segmentation classes.
        class_weights: Optional float tensor of shape [num_classes] for class weighting.
    """

    def __init__(self, num_classes: int = 17, class_weights: torch.Tensor = None):
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer('class_weights', class_weights)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight_map: torch.Tensor,
    ) -> torch.Tensor:
        """Compute confidence-weighted cross-entropy.

        Args:
            pred: Logits [B, C, H, W].
            target: Pseudo-label class indices [B, H, W].
            weight_map: Per-pixel confidence weights [B, H, W] in [0, 1].

        Returns:
            Scalar weighted loss.
        """
        assert pred.dim() == 4, f"Expected 4D pred, got {pred.shape}"
        assert target.dim() == 3, f"Expected 3D target, got {target.shape}"
        assert weight_map.dim() == 3, f"Expected 3D weight_map, got {weight_map.shape}"

        # Clamp target defensively: pseudo_target is argmax but fp16 NaN → undefined index
        C = pred.shape[1]
        invalid = (target < 0) | (target >= C)
        if invalid.any():
            import warnings
            bad = target[invalid].unique().tolist()
            warnings.warn(f"[WeightedCE] {invalid.sum()} invalid targets found: {bad}. Clamping.")
            target = target.clamp(0, C - 1)

        # Use float32 to avoid fp16 overflow/NaN under AMP; target is argmax in [0, C-1]
        ce_unreduced = F.cross_entropy(pred.float(), target, reduction='none')  # [B, H, W]

        # Apply class weight per pixel manually (safe indexing, no ignore_index conflict)
        if self.class_weights is not None:
            cls_w = self.class_weights.to(pred.device)
            ce_unreduced = ce_unreduced * cls_w[target]

        weighted_loss = ce_unreduced * weight_map

        if weight_map.sum() > 0:
            loss = weighted_loss.sum() / weight_map.sum().clamp(min=1.0)
        else:
            loss = weighted_loss.mean()

        return loss
