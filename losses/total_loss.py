"""
Total loss for UA-MambaSeg training with progressive scheduling.

Components:
    1. L_sup:     Partial CE on scribble-annotated pixels (both branches)
    2. L_pseudo:  Confidence-weighted CE on pseudo-label pixels (both branches)
    3. L_consist: MSE consistency between branches on uncertain regions

Progressive scheduling:
    - rampup coefficient linearly increases from 0 to 1 over rampup_epochs
    - L_pseudo is scaled by rampup to avoid noisy pseudo-labels early in training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .partial_ce import PartialCrossEntropyLoss
from .weighted_ce import WeightedCrossEntropyLoss


class TotalLoss(nn.Module):
    """Combined loss with progressive pseudo-label scheduling.

    Args:
        num_classes: Number of segmentation classes.
        ignore_index: Label for unlabeled pixels.
        lambda_pseudo_max: Maximum weight for pseudo-label loss.
        lambda_consist: Weight for consistency loss.
        rampup_epochs: Number of epochs for linear rampup.
        confidence_threshold: Threshold for consistency mask.
    """

    def __init__(
        self,
        num_classes: int = 17,
        ignore_index: int = 255,
        lambda_pseudo_max: float = 0.5,
        lambda_consist: float = 0.5,
        rampup_epochs: int = 50,
        confidence_threshold: float = 0.8,
    ):
        super().__init__()
        self.lambda_pseudo_max = lambda_pseudo_max
        self.lambda_consist = lambda_consist
        self.rampup_epochs = rampup_epochs
        self.confidence_threshold = confidence_threshold

        self.partial_ce = PartialCrossEntropyLoss(ignore_index=ignore_index)
        self.weighted_ce = WeightedCrossEntropyLoss(num_classes=num_classes)

    def _get_rampup(self, epoch: int) -> float:
        """Linear rampup coefficient."""
        if self.rampup_epochs <= 0:
            return 1.0
        return min(1.0, epoch / self.rampup_epochs)

    def forward(
        self,
        model_output: dict,
        scribble: torch.Tensor,
        epoch: int,
    ) -> tuple:
        """Compute total loss.

        Args:
            model_output: Dictionary from UAMambaSeg.forward() containing:
                - pred_h, pred_d: logits from both branches
                - prob_h, prob_d: softmax probabilities
                - confidence: per-pixel confidence from UEM
                - pseudo_labels: refined pseudo-labels from ALP
            scribble: Scribble annotation [B, H, W].
            epoch: Current training epoch (for rampup).

        Returns:
            Tuple of (total_loss, loss_dict) where loss_dict has individual components.
        """
        pred_h = model_output['pred_h']
        confidence = model_output['confidence']

        has_dual = 'pred_d' in model_output
        pred_d = model_output.get('pred_d', pred_h)

        # 1. Supervised loss on scribble pixels
        l_sup_h = self.partial_ce(pred_h, scribble)
        l_sup_d = self.partial_ce(pred_d, scribble) if has_dual else torch.tensor(0.0, device=pred_h.device)
        l_sup = l_sup_h + l_sup_d

        # 2. Pseudo-label loss (confidence-weighted)
        l_pseudo = torch.tensor(0.0, device=pred_h.device)
        if 'pseudo_labels' in model_output:
            pseudo_target = model_output['pseudo_labels'].detach().argmax(dim=1)
            weight_map = confidence.detach()

            l_pseudo_h = self.weighted_ce(pred_h, pseudo_target, weight_map)
            l_pseudo_d = (self.weighted_ce(pred_d, pseudo_target, weight_map)
                          if has_dual else torch.tensor(0.0, device=pred_h.device))
            l_pseudo = l_pseudo_h + l_pseudo_d

        # 3. Consistency loss on uncertain regions (where branches should converge)
        l_consist = torch.tensor(0.0, device=pred_h.device)
        conf_mask_ratio = 0.0
        if has_dual:
            prob_h = model_output['prob_h']
            prob_d = model_output['prob_d']
            conf_mask = ((confidence > 0.3) & (confidence < 0.7)).float().detach()
            conf_mask_ratio = conf_mask.mean().item()

            mse = F.mse_loss(prob_h, prob_d.detach(), reduction='none')
            mse = mse.mean(dim=1)  # average over classes: [B, H, W]
            l_consist = (mse * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)

        # Progressive weighting
        rampup = self._get_rampup(epoch)

        total = l_sup + rampup * self.lambda_pseudo_max * l_pseudo + self.lambda_consist * l_consist

        loss_dict = {
            'L_total': total.item(),
            'L_sup': l_sup.item(),
            'L_pseudo': l_pseudo.item(),
            'L_consist': l_consist.item(),
            'rampup': rampup,
            'conf_mask_ratio': conf_mask_ratio,
        }

        return total, loss_dict
