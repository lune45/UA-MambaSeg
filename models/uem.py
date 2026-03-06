"""
Uncertainty Estimation Module (UEM).

Estimates pixel-level uncertainty from the prediction disagreement between
the two branches (Branch-H and Branch-D). Uncertainty is computed as the
normalized entropy of the averaged probability map.

High uncertainty → low confidence → down-weight pseudo label at that pixel.
"""

import math
import torch
import torch.nn as nn


class UncertaintyEstimationModule(nn.Module):
    """Pixel-level uncertainty estimation from dual-branch predictions.

    Args:
        num_classes: Number of segmentation classes.
        eps: Small constant for numerical stability in log.
    """

    def __init__(self, num_classes: int, eps: float = 1e-8):
        super().__init__()
        self.num_classes = num_classes
        self.log_num_classes = math.log(num_classes)
        self.eps = eps

    def forward(
        self,
        pred_h: torch.Tensor,
        pred_d: torch.Tensor,
    ) -> dict:
        """Compute uncertainty and confidence maps.

        Args:
            pred_h: Softmax probability from Branch-H [B, C, H, W].
            pred_d: Softmax probability from Branch-D [B, C, H, W].

        Returns:
            Dictionary with:
                'uncertainty': Pixel uncertainty in [0, 1], shape [B, H, W].
                'confidence': 1 - uncertainty, shape [B, H, W].
                'p_mean': Averaged probability, shape [B, C, H, W].
        """
        assert pred_h.shape == pred_d.shape, (
            f"Shape mismatch: pred_h {pred_h.shape} vs pred_d {pred_d.shape}"
        )

        p_mean = (pred_h + pred_d) / 2.0

        entropy = -torch.sum(p_mean * torch.log(p_mean + self.eps), dim=1)  # [B, H, W]

        uncertainty = entropy / self.log_num_classes
        uncertainty = uncertainty.clamp(0.0, 1.0)

        confidence = 1.0 - uncertainty

        return {
            'uncertainty': uncertainty,
            'confidence': confidence,
            'p_mean': p_mean,
        }
