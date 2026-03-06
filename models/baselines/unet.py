"""
Standard 4-level U-Net baseline for comparison.

Used in two modes:
  - unet_fullsup: trained with full annotations + standard CE (upper bound)
  - unet_parce:   trained with scribble annotations + partial CE (lower bound)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two consecutive Conv3×3-BN-ReLU layers."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Standard 4-level U-Net.

    Args:
        in_channels: Input channels (1 for CT/MRI).
        num_classes: Number of output classes.
        channels: Channel dimensions per stage.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 17,
        channels: list = None,
    ):
        super().__init__()
        if channels is None:
            channels = [64, 128, 256, 512]
        ch = channels

        # Encoder
        self.enc1 = ConvBlock(in_channels, ch[0])
        self.enc2 = ConvBlock(ch[0], ch[1])
        self.enc3 = ConvBlock(ch[1], ch[2])
        self.enc4 = ConvBlock(ch[2], ch[3])

        self.pool = nn.MaxPool2d(2)

        # Decoder
        self.up3 = nn.ConvTranspose2d(ch[3], ch[2], 2, stride=2)
        self.dec3 = ConvBlock(ch[3], ch[2])
        self.up2 = nn.ConvTranspose2d(ch[2], ch[1], 2, stride=2)
        self.dec2 = ConvBlock(ch[2], ch[1])
        self.up1 = nn.ConvTranspose2d(ch[1], ch[0], 2, stride=2)
        self.dec1 = ConvBlock(ch[1], ch[0])

        self.seg_head = nn.Conv2d(ch[0], num_classes, 1)

    def forward(self, x, **kwargs):
        """Forward pass.

        Args:
            x: [B, 1, H, W]

        Returns:
            Dict with 'pred_h' key for compatibility with train.py.
        """
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        pred = self.seg_head(d1)

        return {
            'pred_h': pred,
            'prob_h': F.softmax(pred, dim=1),
            'confidence': torch.ones(x.shape[0], x.shape[2], x.shape[3],
                                     device=x.device),
        }

    def inference(self, x):
        """Inference: return argmax segmentation."""
        self.eval()
        with torch.no_grad():
            out = self.forward(x)
            return out['pred_h'].argmax(dim=1)
