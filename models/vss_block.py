"""
VSS Block: Visual State Space Block for VMamba-based segmentation.

Architecture:
    Input → LayerNorm → Linear → Split into two paths:
        Path A: Linear → SiLU (gate)
        Path B: DWConv 3×3 → SiLU → SS2D → LayerNorm
    Element-wise multiply(A, B) → Linear → Residual connection

Reference: VMamba (Liu et al., 2024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .ss2d import SS2D


class VSSBlock(nn.Module):
    """Visual State Space Block.

    Args:
        dim: Input/output channel dimension.
        d_state: SSM hidden state dimension.
        d_conv: Convolution kernel size in SS2D.
        expand: Expansion ratio for inner dimension.
        scan_mode: 'hv' or 'da' scan direction.
        drop_rate: Dropout rate.
    """

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        d_conv: int = 3,
        expand: float = 2.0,
        scan_mode: str = 'hv',
        drop_rate: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.d_inner = int(dim * expand)

        self.norm = nn.LayerNorm(dim)

        self.in_proj = nn.Linear(dim, self.d_inner * 2, bias=False)

        # Path A: gate branch
        self.gate_proj = nn.Linear(self.d_inner, self.d_inner, bias=False)

        # Path B: SS2D branch
        self.dwconv = nn.Conv2d(
            self.d_inner, self.d_inner,
            kernel_size=3, padding=1, groups=self.d_inner, bias=True,
        )

        self.ss2d = SS2D(
            d_model=self.d_inner,
            d_state=d_state,
            d_conv=d_conv,
            expand=1.0,
            scan_mode=scan_mode,
            dropout=drop_rate,
        )

        self.ss2d_norm = nn.LayerNorm(self.d_inner)

        self.out_proj = nn.Linear(self.d_inner, dim, bias=True)
        self.out_norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor [B, C, H, W].

        Returns:
            Output tensor [B, C, H, W] (same shape as input).
        """
        B, C, H, W = x.shape
        assert C == self.dim, f"Expected {self.dim} channels, got {C}"

        residual = x

        # LayerNorm (need channel-last format)
        z = rearrange(x, 'b c h w -> b h w c')
        z = self.norm(z)

        # Project to 2 * d_inner and split
        z = self.in_proj(z)  # [B, H, W, 2*d_inner]
        z_gate, z_ssm = z.chunk(2, dim=-1)  # each [B, H, W, d_inner]

        # Path A: gate
        gate = F.silu(self.gate_proj(z_gate))  # [B, H, W, d_inner]

        # Path B: DWConv → SiLU → SS2D → Norm
        z_ssm = rearrange(z_ssm, 'b h w c -> b c h w')
        z_ssm = F.silu(self.dwconv(z_ssm))

        # SS2D expects [B, d_inner, H, W], outputs [B, d_inner, H, W]
        z_ssm = self.ss2d(z_ssm)

        z_ssm = rearrange(z_ssm, 'b c h w -> b h w c')
        z_ssm = self.ss2d_norm(z_ssm)

        # Element-wise multiply
        out = gate * z_ssm  # [B, H, W, d_inner]

        # Output projection
        out = self.out_proj(out)  # [B, H, W, dim]
        out = self.out_norm(out)
        out = self.drop(out)

        out = rearrange(out, 'b h w c -> b c h w')

        return out + residual


class VSSLayer(nn.Module):
    """A layer consisting of multiple VSSBlocks.

    Args:
        dim: Channel dimension.
        depth: Number of VSSBlocks in this layer.
        d_state: SSM state dimension.
        scan_mode: 'hv' or 'da' scan direction.
        drop_rate: Dropout rate.
    """

    def __init__(
        self,
        dim: int,
        depth: int = 2,
        d_state: int = 16,
        d_conv: int = 3,
        expand: float = 2.0,
        scan_mode: str = 'hv',
        drop_rate: float = 0.0,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            VSSBlock(
                dim=dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                scan_mode=scan_mode,
                drop_rate=drop_rate,
            )
            for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through all blocks.

        Args:
            x: [B, C, H, W]

        Returns:
            [B, C, H, W]
        """
        for blk in self.blocks:
            x = blk(x)
        return x
