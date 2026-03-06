"""
Shared Decoder for UA-MambaSeg.

4-level U-Net decoder with skip connections from the encoder.
Both branches (H and D) share the same decoder weights.

Architecture at each level:
    Upsample(bilinear ×2) → Concat(skip) → 2 × Conv3×3-BN-ReLU

Final output: 1×1 Conv → num_classes channels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    """Conv3×3 → BatchNorm → ReLU block.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    """Single decoder level: upsample + concat skip + 2×ConvBNReLU.

    Args:
        in_channels: Channels from previous decoder level (after upsample).
        skip_channels: Channels from encoder skip connection.
        out_channels: Output channels.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = ConvBNReLU(in_channels + skip_channels, out_channels)
        self.conv2 = ConvBNReLU(out_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature from deeper level [B, in_ch, H, W].
            skip: Skip connection from encoder [B, skip_ch, 2H, 2W].

        Returns:
            [B, out_ch, 2H, 2W]
        """
        x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class UNetDecoder(nn.Module):
    """4-level U-Net decoder shared between both branches.

    Takes encoder features from deepest to shallowest and produces
    a segmentation map.

    Args:
        encoder_channels: List of encoder channel dims [C1, C2, C3, C4],
                          e.g. [64, 128, 256, 512].
        num_classes: Number of output segmentation classes.
    """

    def __init__(self, encoder_channels: list = None, num_classes: int = 17):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [64, 128, 256, 512]

        ch = encoder_channels  # [64, 128, 256, 512]

        # Decoder levels (from bottom to top):
        # Level 3: bottleneck(512) + skip3(256) → 256
        # Level 2: up(256) + skip2(128) → 128
        # Level 1: up(128) + skip1(64) → 64
        self.dec3 = DecoderBlock(ch[3], ch[2], ch[2])
        self.dec2 = DecoderBlock(ch[2], ch[1], ch[1])
        self.dec1 = DecoderBlock(ch[1], ch[0], ch[0])

        # Final upsampling to input resolution and classification
        self.final_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvBNReLU(ch[0], ch[0]),
        )
        self.seg_head = nn.Conv2d(ch[0], num_classes, kernel_size=1)

    def forward(self, features: list) -> dict:
        """Forward pass.

        Args:
            features: List of 4 encoder features [f1, f2, f3, f4],
                      from shallow (large spatial) to deep (small spatial).
                      f1: [B, 64, H/2, W/2]
                      f2: [B, 128, H/4, W/4]
                      f3: [B, 256, H/8, W/8]
                      f4: [B, 512, H/16, W/16]

        Returns:
            Dictionary with:
                'pred': Logits [B, num_classes, H, W]
                'features': Intermediate feature at 1/4 resolution [B, 128, H/4, W/4]
        """
        f1, f2, f3, f4 = features

        d3 = self.dec3(f4, f3)   # [B, 256, H/8, W/8]
        d2 = self.dec2(d3, f2)   # [B, 128, H/4, W/4]
        d1 = self.dec1(d2, f1)   # [B, 64, H/2, W/2]

        out = self.final_up(d1)  # [B, 64, H, W]
        pred = self.seg_head(out)  # [B, num_classes, H, W]

        return {
            'pred': pred,
            'features': d2,  # 1/4 resolution features for ALP
        }
