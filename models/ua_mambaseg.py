"""
UA-MambaSeg: Uncertainty-Aware Diverse-Scan Mamba for
Scribble-Supervised Medical Image Segmentation.

Dual-branch Student-Teacher architecture:
    - Branch-H (Student): HV scan VMamba encoder → decoder_h
    - Branch-D (Teacher): DA scan VMamba encoder → decoder_d

At inference, only Branch-H (encoder_h + decoder_h) is used.
UEM estimates uncertainty from dual-branch disagreement.
ALP propagates scribble labels using affinity and uncertainty weighting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import VMambaEncoder
from .decoder import UNetDecoder
from .uem import UncertaintyEstimationModule
from .alp import AffinityLabelPropagation


class UAMambaSeg(nn.Module):
    """UA-MambaSeg: dual-branch Mamba segmentation with uncertainty guidance.

    Args:
        in_channels: Input image channels (1 for CT/MRI).
        num_classes: Number of segmentation classes.
        encoder_channels: Channel dimensions for each encoder stage.
        d_state: SSM state dimension.
        drop_rate: Dropout rate.
        affinity_temperature: Temperature for ALP affinity softmax.
        ignore_index: Label for unlabeled scribble pixels.
        diverse_scan: If False, both branches use 'hv' scan (ablation abl-1).
        use_uem: If False, confidence is always 1.0 (ablation abl-2).
        use_alp: If False, pseudo-labels come from model prediction average (ablation abl-3).
        dual_branch: If False, only Branch-H is used (ablation abl-5).
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 17,
        encoder_channels: list = None,
        d_state: int = 16,
        drop_rate: float = 0.1,
        affinity_temperature: float = 0.1,
        ignore_index: int = 255,
        diverse_scan: bool = True,
        use_uem: bool = True,
        use_alp: bool = True,
        dual_branch: bool = True,
    ):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [64, 128, 256, 512]

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.use_uem = use_uem
        self.use_alp = use_alp
        self.dual_branch = dual_branch

        # Branch-H encoder (Student): horizontal + vertical scan
        self.encoder_h = VMambaEncoder(
            in_channels=in_channels,
            channels=encoder_channels,
            d_state=d_state,
            scan_mode='hv',
            drop_rate=drop_rate,
        )

        # Branch-D encoder (Teacher): diagonal + anti-diagonal scan
        if dual_branch:
            d_scan = 'da' if diverse_scan else 'hv'
            self.encoder_d = VMambaEncoder(
                in_channels=in_channels,
                channels=encoder_channels,
                d_state=d_state,
                scan_mode=d_scan,
                drop_rate=drop_rate,
            )

        # Independent decoders (separate weights → diverse predictions → meaningful L_consist)
        self.decoder_h = UNetDecoder(
            encoder_channels=encoder_channels,
            num_classes=num_classes,
        )
        if dual_branch:
            self.decoder_d = UNetDecoder(
                encoder_channels=encoder_channels,
                num_classes=num_classes,
            )

        # Uncertainty estimation module
        if use_uem and dual_branch:
            self.uem = UncertaintyEstimationModule(num_classes=num_classes)

        # Affinity label propagation (3-step walk, conf_cap=0.7 → ALP最多贡献30%)
        if use_alp:
            self.alp = AffinityLabelPropagation(
                temperature=affinity_temperature,
                num_classes=num_classes,
                ignore_index=ignore_index,
                propagation_steps=3,
                conf_cap=0.7,
            )

    def forward(
        self,
        x: torch.Tensor,
        scribble: torch.Tensor = None,
    ) -> dict:
        """Forward pass.

        Args:
            x: Input image [B, 1, H, W].
            scribble: Scribble labels [B, H, W] (only needed during training).

        Returns:
            Dictionary with:
                'pred_h': Branch-H logits [B, num_classes, H, W]
                'pred_d': Branch-D logits [B, num_classes, H, W] (if dual_branch)
                'prob_h': Branch-H softmax [B, num_classes, H, W]
                'prob_d': Branch-D softmax [B, num_classes, H, W] (if dual_branch)
                'uncertainty': Uncertainty map [B, H, W] (if use_uem)
                'confidence': Confidence map [B, H, W] (if use_uem)
                'pseudo_labels': Refined pseudo-labels [B, num_classes, H, W] (if training)
                'features_h': Encoder features for visualization
        """
        # Branch-H (Student)
        enc_h = self.encoder_h(x)
        dec_h = self.decoder_h(enc_h['features'])
        pred_h = dec_h['pred']
        prob_h = F.softmax(pred_h, dim=1)

        output = {
            'pred_h': pred_h,
            'prob_h': prob_h,
            'features_h': dec_h['features'],
        }

        if not self.dual_branch:
            output['confidence'] = torch.ones(
                x.shape[0], x.shape[2], x.shape[3], device=x.device
            )
            return output

        # Branch-D (Teacher)
        enc_d = self.encoder_d(x)
        dec_d = self.decoder_d(enc_d['features'])
        pred_d = dec_d['pred']
        prob_d = F.softmax(pred_d, dim=1)

        output['pred_d'] = pred_d
        output['prob_d'] = prob_d
        output['features_d'] = dec_d['features']

        # Uncertainty estimation
        if self.use_uem:
            uem_out = self.uem(prob_h, prob_d)
            output['uncertainty'] = uem_out['uncertainty']
            output['confidence'] = uem_out['confidence']
            output['p_mean'] = uem_out['p_mean']
        else:
            output['confidence'] = torch.ones(
                x.shape[0], x.shape[2], x.shape[3], device=x.device
            )
            output['p_mean'] = (prob_h + prob_d) / 2.0

        # Affinity label propagation (only during training)
        if self.training and scribble is not None:
            # Use average of both branches' features for affinity
            avg_features = (dec_h['features'] + dec_d['features']) / 2.0

            if self.use_alp:
                pseudo = self.alp(
                    features=avg_features,
                    scribble_labels=scribble,
                    model_pred=output['p_mean'],
                    confidence=output['confidence'],
                )
            else:
                pseudo = output['p_mean']

            output['pseudo_labels'] = pseudo

        return output

    def inference(self, x: torch.Tensor) -> torch.Tensor:
        """Inference-only forward pass using Branch-H only.

        Args:
            x: Input image [B, 1, H, W].

        Returns:
            Predicted segmentation [B, H, W] (integer class labels).
        """
        self.eval()
        with torch.no_grad():
            enc_h = self.encoder_h(x)
            dec_h = self.decoder_h(enc_h['features'])
            pred = dec_h['pred']
            return pred.argmax(dim=1)

    def inference_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Inference-only forward pass returning softmax probabilities.

        Args:
            x: Input image [B, 1, H, W].

        Returns:
            Probability map [B, num_classes, H, W].
        """
        self.eval()
        with torch.no_grad():
            enc_h = self.encoder_h(x)
            dec_h = self.decoder_h(enc_h['features'])
            return F.softmax(dec_h['pred'], dim=1)
