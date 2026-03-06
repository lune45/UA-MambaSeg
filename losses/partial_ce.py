"""
Partial Cross-Entropy Loss for scribble supervision.

Only computes loss on pixels that have valid scribble annotations
(i.e., where label != ignore_index). Unlabeled pixels are excluded.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialCrossEntropyLoss(nn.Module):
    """Cross-entropy loss computed only on labeled (scribble) pixels.

    Args:
        ignore_index: Label value for unlabeled pixels (default 255).
    """

    def __init__(self, ignore_index: int = 255):
        super().__init__()
        self.ignore_index = ignore_index
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='mean')

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute partial cross-entropy.

        Args:
            pred: Logits [B, C, H, W].
            target: Scribble labels [B, H, W] with ignore_index for unlabeled.

        Returns:
            Scalar loss (mean over labeled pixels only).
        """
        assert pred.dim() == 4, f"Expected 4D pred, got {pred.shape}"
        assert target.dim() == 3, f"Expected 3D target, got {target.shape}"

        mask = (target != self.ignore_index)
        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        return self.ce(pred, target)
