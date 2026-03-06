"""
VMamba Encoder for UA-MambaSeg.

4-level hierarchical encoder with VSS Blocks at each stage.
Each stage: 2 × VSSBlock + downsampling (strided convolution).

Two independent encoders are used:
    - Branch-H: horizontal+vertical scan (scan_mode='hv')
    - Branch-D: diagonal+anti-diagonal scan (scan_mode='da')
"""

import torch
import torch.nn as nn

from .vss_block import VSSLayer


class PatchEmbed(nn.Module):
    """Initial patch embedding: project input image to feature space.

    Uses a 7×7 convolution with stride 2 for initial downsampling,
    followed by BatchNorm and ReLU.

    Args:
        in_channels: Number of input channels (1 for CT, 1 for MRI).
        embed_dim: Output embedding dimension.
    """

    def __init__(self, in_channels: int = 1, embed_dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_channels, H, W]
        Returns:
            [B, embed_dim, H/2, W/2]
        """
        return self.proj(x)


class Downsample(nn.Module):
    """Downsample by 2× using strided convolution.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class VMambaEncoder(nn.Module):
    """4-level hierarchical VMamba encoder.

    Architecture:
        PatchEmbed → Stage1 → Down → Stage2 → Down → Stage3 → Down → Stage4

    Each stage contains 2 VSSBlocks with the specified scan mode.

    Args:
        in_channels: Input image channels.
        channels: List of channel dimensions for 4 stages, e.g. [64, 128, 256, 512].
        d_state: SSM state dimension.
        scan_mode: 'hv' or 'da'.
        drop_rate: Dropout rate.
        blocks_per_stage: Number of VSSBlocks per stage (default 2).
    """

    def __init__(
        self,
        in_channels: int = 1,
        channels: list = None,
        d_state: int = 16,
        scan_mode: str = 'hv',
        drop_rate: float = 0.0,
        blocks_per_stage: int = 2,
    ):
        super().__init__()
        if channels is None:
            channels = [64, 128, 256, 512]
        assert len(channels) == 4, f"Expected 4 channel stages, got {len(channels)}"

        self.channels = channels
        self.patch_embed = PatchEmbed(in_channels, channels[0])

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i in range(4):
            self.stages.append(
                VSSLayer(
                    dim=channels[i],
                    depth=blocks_per_stage,
                    d_state=d_state,
                    scan_mode=scan_mode,
                    drop_rate=drop_rate,
                )
            )
            if i < 3:
                self.downsamples.append(
                    Downsample(channels[i], channels[i + 1])
                )

    def forward(self, x: torch.Tensor) -> dict:
        """Forward pass returning multi-scale features.

        Args:
            x: Input image [B, in_channels, H, W].

        Returns:
            Dictionary with:
                'features': list of 4 feature maps at each stage
                    [B, C_i, H_i, W_i] where H_i = H/(2^(i+1)), W_i = W/(2^(i+1))
                'bottleneck': deepest feature [B, C_4, H/16, W/16]
        """
        x = self.patch_embed(x)  # [B, C0, H/2, W/2]

        features = []
        for i in range(4):
            x = self.stages[i](x)
            features.append(x)
            if i < 3:
                x = self.downsamples[i](x)

        return {
            'features': features,
            'bottleneck': features[-1],
        }
