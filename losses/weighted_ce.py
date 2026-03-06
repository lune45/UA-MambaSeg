"""
Confidence-Weighted Cross-Entropy Loss for pseudo-label supervision.

Each pixel's loss is weighted by its confidence score from UEM.
Higher confidence → higher weight → more influence on training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedCrossEntropyLoss(nn.Module):
    """Cross-entropy loss weighted by per-pixel confidence.

    Args:
        num_classes: Number of segmentation classes.
    """

    def __init__(self, num_classes: int = 17):
        super().__init__()
        self.num_classes = num_classes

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

        ce_unreduced = F.cross_entropy(
            pred, target, reduction='none'
        )  # [B, H, W]

        weighted_loss = ce_unreduced * weight_map

        if weight_map.sum() > 0:
            loss = weighted_loss.sum() / weight_map.sum().clamp(min=1.0)
        else:
            loss = weighted_loss.mean()

        return loss
