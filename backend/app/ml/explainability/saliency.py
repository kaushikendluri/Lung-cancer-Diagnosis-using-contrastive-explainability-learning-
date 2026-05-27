"""Vanilla saliency map — gradient of class score w.r.t. input voxels."""
from __future__ import annotations

import torch
import torch.nn as nn


def vanilla_saliency(model: nn.Module, x: torch.Tensor, target_class: int | None = None) -> torch.Tensor:
    """Return saliency map (B, D, H, W) in [0, 1] = |∂score/∂x| max over channels."""
    model.eval()
    x = x.clone().detach().requires_grad_(True)
    out = model(x)
    logits = out["logits"] if isinstance(out, dict) else out
    if target_class is None:
        target_class = int(logits.argmax(dim=1)[0].item())
    score = logits[:, target_class].sum()
    model.zero_grad(set_to_none=True)
    score.backward()
    sal = x.grad.detach().abs()           # (B, 1, D, H, W)
    sal = sal.amax(dim=1)                  # (B, D, H, W)
    sal_flat = sal.view(sal.size(0), -1)
    s_min = sal_flat.min(dim=1, keepdim=True).values
    s_max = sal_flat.max(dim=1, keepdim=True).values
    sal_flat = (sal_flat - s_min) / (s_max - s_min + 1e-6)
    return sal_flat.view_as(sal)
