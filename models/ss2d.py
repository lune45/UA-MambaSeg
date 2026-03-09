"""
SS2D: Selective Scan 2D module with multiple scan direction support.

Implements the core 2D selective scan mechanism from VMamba, extended to
support horizontal+vertical (HV) and diagonal+anti-diagonal (DA) scan patterns.

Scan Directions:
    HV mode (Branch-H):
        path1: left-to-right row scan
        path2: top-to-bottom column scan
        path3: reverse of path1
        path4: reverse of path2

    DA mode (Branch-D):
        path1: top-left to bottom-right diagonal scan
        path2: top-right to bottom-left anti-diagonal scan
        path3: reverse of path1
        path4: reverse of path2
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    HAS_CUDA_SELECTIVE_SCAN = True
except ImportError:
    HAS_CUDA_SELECTIVE_SCAN = False


class SS2D(nn.Module):
    """Selective Scan 2D with configurable scan directions.

    Args:
        d_model: Input channel dimension.
        d_state: SSM state dimension (default 16).
        d_conv: Local convolution width (default 3).
        expand: Expansion factor for inner dimension (default 2).
        scan_mode: 'hv' for horizontal+vertical, 'da' for diagonal+anti-diagonal.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 3,
        expand: float = 2.0,
        scan_mode: str = 'hv',
        dropout: float = 0.0,
    ):
        super().__init__()
        assert scan_mode in ('hv', 'da'), f"scan_mode must be 'hv' or 'da', got {scan_mode}"

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.scan_mode = scan_mode
        self.d_inner = int(d_model * expand)
        self.n_directions = 4

        self.dt_rank = math.ceil(self.d_model / 16)

        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)
                      .unsqueeze(0).repeat(self.d_inner, 1))
        )
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        self.conv1d = nn.Conv1d(
            self.d_inner * self.n_directions,
            self.d_inner * self.n_directions,
            kernel_size=d_conv,
            padding=d_conv // 2,
            groups=self.d_inner * self.n_directions,
            bias=True,
        )

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def _scan_hv(self, x: torch.Tensor) -> list:
        """Generate 4 scan sequences for horizontal+vertical mode.

        Args:
            x: [B, C, H, W]

        Returns:
            List of 4 tensors, each [B, C, L] where L = H*W.
        """
        B, C, H, W = x.shape

        # path1: row-major (left-to-right, top-to-bottom)
        s1 = rearrange(x, 'b c h w -> b c (h w)')

        # path2: column-major (top-to-bottom, left-to-right)
        s2 = rearrange(x, 'b c h w -> b c (w h)')

        # path3: reverse of path1
        s3 = s1.flip(dims=[-1])

        # path4: reverse of path2
        s4 = s2.flip(dims=[-1])

        return [s1, s2, s3, s4]

    def _unscan_hv(self, seqs: list, H: int, W: int) -> torch.Tensor:
        """Reconstruct 2D feature map from HV scan sequences.

        Args:
            seqs: List of 4 tensors, each [B, C, L].
            H, W: Spatial dimensions.

        Returns:
            Merged tensor [B, C, H, W].
        """
        # path1: direct reshape
        y1 = rearrange(seqs[0], 'b c (h w) -> b c h w', h=H, w=W)

        # path2: column-major back to row-major
        y2 = rearrange(seqs[1], 'b c (w h) -> b c h w', h=H, w=W)

        # path3: reverse back then reshape
        y3 = rearrange(seqs[2].flip(dims=[-1]), 'b c (h w) -> b c h w', h=H, w=W)

        # path4: reverse back then column-major reshape
        y4 = rearrange(seqs[3].flip(dims=[-1]), 'b c (w h) -> b c h w', h=H, w=W)

        return (y1 + y2 + y3 + y4) / 4.0

    def _get_diagonal_indices(self, H: int, W: int, device: torch.device):
        """Compute index mappings for diagonal scan patterns.

        Args:
            H, W: Spatial dimensions.
            device: Target device.

        Returns:
            (diag_indices, anti_diag_indices): Each is a LongTensor of shape [H*W].
        """
        coords = torch.stack(torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing='ij'
        ), dim=-1).reshape(-1, 2)  # [H*W, 2]
        rows, cols = coords[:, 0], coords[:, 1]

        # Diagonal: sort by (row+col), then by row within same diagonal
        diag_key = rows * max(H, W) + cols
        diag_sum = rows + cols
        _, diag_order = torch.sort(diag_sum * (H * W) + diag_key)

        # Anti-diagonal: sort by (row - col + W - 1), then by row
        anti_sum = rows - cols + (W - 1)
        _, anti_order = torch.sort(anti_sum * (H * W) + diag_key)

        return diag_order, anti_order

    def _scan_da(self, x: torch.Tensor) -> list:
        """Generate 4 scan sequences for diagonal+anti-diagonal mode.

        Args:
            x: [B, C, H, W]

        Returns:
            List of 4 tensors, each [B, C, L].
        """
        B, C, H, W = x.shape
        L = H * W

        x_flat = rearrange(x, 'b c h w -> b c (h w)')  # [B, C, L]
        diag_idx, anti_idx = self._get_diagonal_indices(H, W, x.device)

        # path1: diagonal scan (top-left → bottom-right diagonals)
        s1 = torch.gather(x_flat, 2, diag_idx.unsqueeze(0).unsqueeze(0).expand(B, C, L))

        # path2: anti-diagonal scan (top-right → bottom-left diagonals)
        s2 = torch.gather(x_flat, 2, anti_idx.unsqueeze(0).unsqueeze(0).expand(B, C, L))

        # path3/4: reverse scans
        s3 = s1.flip(dims=[-1])
        s4 = s2.flip(dims=[-1])

        return [s1, s2, s3, s4]

    def _unscan_da(self, seqs: list, H: int, W: int) -> torch.Tensor:
        """Reconstruct 2D feature from diagonal scan sequences.

        Args:
            seqs: List of 4 tensors, each [B, C, L].
            H, W: Spatial dimensions.

        Returns:
            Merged tensor [B, C, H, W].
        """
        B, C, L = seqs[0].shape
        diag_idx, anti_idx = self._get_diagonal_indices(H, W, seqs[0].device)

        # Invert permutation
        inv_diag = torch.argsort(diag_idx)
        inv_anti = torch.argsort(anti_idx)

        y1 = torch.gather(seqs[0], 2, inv_diag.unsqueeze(0).unsqueeze(0).expand(B, C, L))
        y2 = torch.gather(seqs[1], 2, inv_anti.unsqueeze(0).unsqueeze(0).expand(B, C, L))
        y3 = torch.gather(seqs[2].flip(dims=[-1]), 2,
                          inv_diag.unsqueeze(0).unsqueeze(0).expand(B, C, L))
        y4 = torch.gather(seqs[3].flip(dims=[-1]), 2,
                          inv_anti.unsqueeze(0).unsqueeze(0).expand(B, C, L))

        y = (y1 + y2 + y3 + y4) / 4.0
        return rearrange(y, 'b c (h w) -> b c h w', h=H, w=W)

    def _selective_scan(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Apply selective scan (S6) on a 1D sequence.

        Uses mamba-ssm CUDA kernel when available for ~10x speedup,
        falls back to pure PyTorch sequential scan otherwise.

        Args:
            x_seq: Input sequence [B, D, L].

        Returns:
            Output sequence [B, D, L].
        """
        B, D, L = x_seq.shape

        x_proj = self.x_proj(rearrange(x_seq, 'b d l -> (b l) d'))
        x_proj = rearrange(x_proj, '(b l) d -> b l d', b=B, l=L)

        dt = x_proj[:, :, :self.dt_rank]
        B_ssm = x_proj[:, :, self.dt_rank:self.dt_rank + self.d_state]
        C_ssm = x_proj[:, :, self.dt_rank + self.d_state:]

        dt = self.dt_proj(dt)  # [B, L, D]

        A = -torch.exp(self.A_log.float())  # [D, N]

        if HAS_CUDA_SELECTIVE_SCAN and x_seq.is_cuda:
            dt_t = dt.transpose(1, 2).contiguous()  # [B, D, L]
            B_t = B_ssm.transpose(1, 2).contiguous()  # [B, N, L]
            C_t = C_ssm.transpose(1, 2).contiguous()  # [B, N, L]
            y = selective_scan_fn(
                x_seq.contiguous(), dt_t, A, B_t, C_t,
                D=self.D.float(), delta_softplus=True,
            )
        else:
            dt = F.softplus(dt).transpose(1, 2)  # [B, D, L]
            y = self._scan_sequential(x_seq, dt, A, B_ssm, C_ssm, D=self.D)

        return y

    def _scan_sequential(self, x, dt, A, B_ssm, C_ssm, D):
        """Run the sequential SSM scan.

        Args:
            x: [B, D, L] input
            dt: [B, D, L] timestep
            A: [D, N] state matrix
            B_ssm: [B, L, N] input matrix
            C_ssm: [B, L, N] output matrix
            D: [D] skip connection

        Returns:
            y: [B, D, L] output
        """
        B_batch, Dim, L = x.shape
        N = self.d_state

        # dt * A => deltaA: [B, D, L, N]
        deltaA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(2))  # [B, D, L, N]
        # dt * B * x => deltaB_x: [B, D, L, N]
        deltaB = dt.unsqueeze(-1) * B_ssm.unsqueeze(1)  # [B, D, L, N]
        deltaB_x = deltaB * x.unsqueeze(-1)  # [B, D, L, N]

        # Sequential scan with parallel-friendly chunked approach
        h = torch.zeros(B_batch, Dim, N, device=x.device, dtype=x.dtype)
        ys = []

        for t in range(L):
            h = deltaA[:, :, t] * h + deltaB_x[:, :, t]  # [B, D, N]
            y_t = (h * C_ssm[:, t].unsqueeze(1)).sum(dim=-1)  # [B, D]
            ys.append(y_t)

        y = torch.stack(ys, dim=-1)  # [B, D, L]
        y = y + x * D.unsqueeze(0).unsqueeze(-1)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of SS2D.

        Args:
            x: Input tensor [B, C, H, W] where C = d_inner.

        Returns:
            Output tensor [B, d_model, H, W].
        """
        B, C, H, W = x.shape
        assert C == self.d_inner, f"Expected {self.d_inner} channels, got {C}"

        # Multi-direction scanning
        if self.scan_mode == 'hv':
            scan_seqs = self._scan_hv(x)
        else:
            scan_seqs = self._scan_da(x)

        # Concatenate all directions for grouped conv
        merged = torch.cat(scan_seqs, dim=1)  # [B, 4*D, L]

        # Local convolution
        merged = self.conv1d(merged)
        merged = F.silu(merged)

        # Split back into directions
        chunks = torch.chunk(merged, self.n_directions, dim=1)  # list of [B, D, L]

        # Apply selective scan to each direction
        out_seqs = []
        for seq in chunks:
            out_seqs.append(self._selective_scan(seq))

        # Merge back to 2D
        if self.scan_mode == 'hv':
            y = self._unscan_hv(out_seqs, H, W)
        else:
            y = self._unscan_da(out_seqs, H, W)

        # Output projection
        y = rearrange(y, 'b c h w -> b h w c')
        y = self.out_proj(y)
        y = self.dropout(y)
        y = rearrange(y, 'b h w c -> b c h w')

        return y
