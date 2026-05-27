"""Implements **Module 2: Global Context Attention** from the report.

A lightweight transformer encoder applied over flattened spatial-temporal tokens.
The deepest backbone feature map ``(B, C, D', H', W')`` is reshaped into
``(B, N, C)`` tokens where ``N = D'·H'·W'``, then refined by multi-head self-attention.

This gives the model long-range context across all volumetric positions, which
the report describes as the "global context attention" mechanism that goes beyond
local 3D convolutions.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GlobalContextAttention(nn.Module):
    """Single-layer transformer encoder + residual projection back to feature-map shape."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )
        # learned positional embeddings (added on the fly to support variable N)
        self.pos_proj = nn.Linear(3, embed_dim)

    @staticmethod
    def _pos_grid(d: int, h: int, w: int, device: torch.device) -> torch.Tensor:
        """Build a normalized (D·H·W, 3) coordinate grid in [-1, 1]."""
        zz, yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, d, device=device),
            torch.linspace(-1.0, 1.0, h, device=device),
            torch.linspace(-1.0, 1.0, w, device=device),
            indexing="ij",
        )
        return torch.stack([zz, yy, xx], dim=-1).reshape(-1, 3)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x``: (B, C, D, H, W) → returns refined map ``(B, C, D, H, W)`` and the attention weights (B, num_heads, N, N).

        The returned attention weights are reduced over heads when used for explainability.
        """
        b, c, d, h, w = x.shape
        n = d * h * w
        # flatten spatial dims to tokens (B, N, C)
        tokens = x.flatten(2).transpose(1, 2)
        pos = self.pos_proj(self._pos_grid(d, h, w, x.device)).unsqueeze(0)  # (1, N, C)
        tokens = tokens + pos

        # self-attention block
        q = self.norm1(tokens)
        attn_out, attn_w = self.attn(q, q, q, need_weights=True, average_attn_weights=False)
        tokens = tokens + attn_out

        # MLP block
        tokens = tokens + self.mlp(self.norm2(tokens))

        # back to (B, C, D, H, W)
        refined = tokens.transpose(1, 2).reshape(b, c, d, h, w)
        return refined, attn_w
