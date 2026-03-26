"""
Total loss for UA-MambaSeg training with progressive scheduling.

Components:
    1. L_sup:     Partial CE on scribble-annotated pixels (both branches)
    2. L_pseudo:  Confidence-weighted CE on pseudo-label pixels (both branches)
    3. L_consist: MSE consistency between branches on uncertain regions
    4. L_diverse: Negative MSE in low-confidence regions (encourages branch divergence)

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
        confidence_threshold: float = 0.65,
        consist_low: float = 0.2,
        consist_high: float = 0.8,
        class_weights: torch.Tensor = None,
        pseudo_conf_high: float = 0.8,
        pseudo_conf_low: float = 0.6,
        pseudo_soft_weight: float = 0.5,
    ):
        super().__init__()
        self.lambda_pseudo_max = lambda_pseudo_max
        self.lambda_consist = lambda_consist
        self.rampup_epochs = rampup_epochs
        self.confidence_threshold = confidence_threshold
        self.consist_low = consist_low
        self.consist_high = consist_high
        self.pseudo_conf_high = pseudo_conf_high
        self.pseudo_conf_low = pseudo_conf_low
        self.pseudo_soft_weight = pseudo_soft_weight

        self.partial_ce = PartialCrossEntropyLoss(
            ignore_index=ignore_index, class_weights=class_weights
        )
        self.weighted_ce = WeightedCrossEntropyLoss(
            num_classes=num_classes, class_weights=class_weights
        )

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

        # 2. Pseudo-label loss (confidence-weighted with quality filtering)
        l_pseudo = torch.tensor(0.0, device=pred_h.device)
        if 'pseudo_labels' in model_output:
            # Cast to fp32 + sanitize NaN/inf + clamp argmax result.
            # fp16 logit overflow → NaN softmax → undefined argmax → garbage class index.
            pseudo_target = (model_output['pseudo_labels']
                             .float()
                             .nan_to_num(nan=0.0, posinf=1.0, neginf=0.0)
                             .detach()
                             .argmax(dim=1)
                             .clamp_(0, pred_h.shape[1] - 1))  # guarantee valid range
            conf_det = confidence.detach()

            # Only pixels with conf > pseudo_conf_low participate;
            # medium-confidence pixels [low, high] get down-weighted by soft_weight.
            weight_map = torch.zeros_like(conf_det)
            high_mask = conf_det > self.pseudo_conf_high
            mid_mask = (conf_det > self.pseudo_conf_low) & ~high_mask
            weight_map[high_mask] = conf_det[high_mask]
            weight_map[mid_mask] = conf_det[mid_mask] * self.pseudo_soft_weight

            # For tiny organs (esophagus=7, adrenal=12) also admit low-confidence pixels
            # (conf in [0.3, pseudo_conf_low]) with a small soft weight = conf * 0.2.
            TINY_CONF_LOW = 0.3
            tiny_mask = (pseudo_target == 7) | (pseudo_target == 12)
            extra_tiny = tiny_mask & (conf_det > TINY_CONF_LOW) & (conf_det <= self.pseudo_conf_low)
            weight_map[extra_tiny] = conf_det[extra_tiny] * 0.2

            l_pseudo_h = self.weighted_ce(pred_h, pseudo_target, weight_map)
            l_pseudo_d = (self.weighted_ce(pred_d, pseudo_target, weight_map)
                          if has_dual else torch.tensor(0.0, device=pred_h.device))
            l_pseudo = l_pseudo_h + l_pseudo_d

        # 3. Consistency loss on uncertain regions (where branches should converge)
        l_consist = torch.tensor(0.0, device=pred_h.device)
        l_diverse = torch.tensor(0.0, device=pred_h.device)
        conf_mask_ratio = 0.0
        if has_dual:
            prob_h = model_output['prob_h']
            prob_d = model_output['prob_d']
            conf_mask = ((confidence > self.consist_low) & (confidence < self.consist_high)).float().detach()
            conf_mask_ratio = conf_mask.mean().item()

            mse = F.mse_loss(prob_h, prob_d.detach(), reduction='none')
            mse = mse.mean(dim=1)  # average over classes: [B, H, W]
            l_consist = (mse * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)

            # 4. L_diverse: push branches apart in low-confidence (highly uncertain) regions.
            # Minimizing -MSE there counteracts L_consist's collapsing effect.
            uncertain_mask = (confidence < 0.6).float().detach()
            masked_count = uncertain_mask.sum().clamp(min=1.0)
            diff = (prob_h - prob_d.detach()).pow(2).mean(dim=1)  # [B, H, W]
            l_diverse = -(diff * uncertain_mask).sum() / masked_count

        # Progressive weighting
        rampup = self._get_rampup(epoch)

        total = (l_sup
                 + rampup * self.lambda_pseudo_max * l_pseudo
                 + self.lambda_consist * l_consist
                 + 0.05 * l_diverse)

        loss_dict = {
            'L_total': total.item(),
            'L_sup': l_sup.item(),
            'L_pseudo': l_pseudo.item(),
            'L_consist': l_consist.item(),
            'L_diverse': l_diverse.item(),
            'rampup': rampup,
            'conf_mask_ratio': conf_mask_ratio,
        }

        return total, loss_dict
