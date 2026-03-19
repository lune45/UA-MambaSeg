"""
Partial Cross-Entropy Loss for scribble supervision.

Only computes loss on pixels that have valid scribble annotations
(i.e., where label != ignore_index). Unlabeled pixels are excluded.
Supports per-class weighting to up-weight small/hard organs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialCrossEntropyLoss(nn.Module):
    """Cross-entropy loss computed only on labeled (scribble) pixels.

    Args:
        ignore_index: Label value for unlabeled pixels (default 255).
        class_weights: Optional float tensor of shape [num_classes] for class weighting.
    """

    def __init__(self, ignore_index: int = 255, class_weights: torch.Tensor = None):
        super().__init__()
        self.ignore_index = ignore_index
        self.register_buffer('class_weights', class_weights)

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

        if self.class_weights is not None:
            cls_w = self.class_weights.to(pred.device)
            # Gather only valid pixels so NO out-of-range target ever reaches F.cross_entropy.
            B, C, H, W = pred.shape
            pred_flat = pred.float().permute(0, 2, 3, 1).reshape(-1, C)  # [B*H*W, C]
            target_flat = target.reshape(-1)                              # [B*H*W]
            valid = mask.reshape(-1)                                       # bool [B*H*W]
            if not valid.any():
                return torch.tensor(0.0, device=pred.device, requires_grad=True)
            valid_pred   = pred_flat[valid]       # [N, C], only labeled pixels
            valid_target = target_flat[valid]     # [N], values in [0, C-1]
            valid_cls_w  = cls_w[valid_target]    # [N]
            ce_per_px = F.cross_entropy(valid_pred, valid_target, reduction='none')  # [N]
            loss = (ce_per_px * valid_cls_w).mean()
        else:
            loss = F.cross_entropy(pred, target, ignore_index=self.ignore_index, reduction='mean')

        return loss
