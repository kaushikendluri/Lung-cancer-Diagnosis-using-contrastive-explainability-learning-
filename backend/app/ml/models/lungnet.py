"""LungNet — the full hybrid model.

Composition (per project report §4.3):
    encoder (3D ResNet, Module 1)
        ↓ c4 feature map
    attention (Global Context, Module 2)
        ↓ refined feature map (kept for Grad-CAM hooks)
    global avg pool → feature vector
        ↙ (classification head — Module 4)        ↘ (projection head — Module 3)
    logits (B, num_classes)                       z (B, projection_dim)  ← for NT-Xent loss
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from app.ml.models.attention import GlobalContextAttention
from app.ml.models.backbone3d import ResNet3D


class LungNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        feature_dim: int = 512,
        projection_dim: int = 128,
        attention_heads: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = ResNet3D()
        self.attention = GlobalContextAttention(
            embed_dim=self.encoder.feature_channels,
            num_heads=attention_heads,
            dropout=dropout,
        )
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.feature_dim = self.encoder.feature_channels

        # Classification head (Module 4)
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )

        # Projection head for SimCLR (Module 3 — contrastive)
        self.projection = nn.Sequential(
            nn.Linear(self.feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, projection_dim),
        )

        # Cache for explainability hooks
        self._last_feature_map: torch.Tensor | None = None  # (B, C, D, H, W) post-attention
        self._last_attn_weights: torch.Tensor | None = None  # (B, heads, N, N)

    @property
    def gradcam_layer(self) -> nn.Module:
        """The layer whose activations / gradients are used for Grad-CAM."""
        return self.encoder.layer4

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.encoder(x)
        c4 = feats["c4"]                       # (B, C, D', H', W')
        refined, attn_w = self.attention(c4)   # (B, C, D', H', W'), (B, heads, N, N)
        self._last_feature_map = refined
        self._last_attn_weights = attn_w

        pooled = self.pool(refined).flatten(1)  # (B, C)
        logits = self.classifier(pooled)
        z = self.projection(pooled)

        return {
            "logits": logits,
            "features": pooled,
            "projection": z,
            "feature_map": refined,
            "attn_weights": attn_w,
        }

    # ---- inference convenience ----
    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward(x)
        return torch.softmax(out["logits"], dim=1)


def build_model(cfg: dict[str, Any] | None = None) -> LungNet:
    """Construct LungNet from a config dictionary (the ``model`` block of train.yaml)."""
    cfg = cfg or {}
    return LungNet(
        num_classes=int(cfg.get("num_classes", 3)),
        feature_dim=int(cfg.get("feature_dim", 512)),
        projection_dim=int(cfg.get("projection_dim", 128)),
        attention_heads=int(cfg.get("attention_heads", 4)),
        dropout=float(cfg.get("dropout", 0.3)),
    )
