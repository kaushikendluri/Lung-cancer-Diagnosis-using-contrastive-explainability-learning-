"""Losses for LungNet.

* ``NTXentLoss`` — SimCLR contrastive loss (Module 3 base term).
* ``SaliencyConsistencyLoss`` — **novel contribution**: forces the Grad-CAM
  maps of two augmented views of the same scan to be similar, so that
  explanations are stable. This is the *Structural Saliency Consistency
  Learning* term from §4.3.3 of the report.
* ``CombinedLoss`` — weighted sum of CrossEntropy + NT-Xent + SaliencyConsistency.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.ml.explainability.gradcam3d import GradCAM3D


class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross-Entropy loss (SimCLR).

    Inputs are two batches of L2-normalizable embeddings ``z1, z2`` of shape (B, d).
    """

    def __init__(self, temperature: float = 0.5) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        b = z1.size(0)
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        reps = torch.cat([z1, z2], dim=0)                    # (2B, d)
        sim = reps @ reps.t() / self.temperature             # (2B, 2B)

        # Mask out self-similarity (diagonal)
        eye = torch.eye(2 * b, dtype=torch.bool, device=reps.device)
        sim = sim.masked_fill(eye, float("-inf"))

        # Positive pairs: (i, i+B) and (i+B, i)
        targets = torch.cat([torch.arange(b, 2 * b), torch.arange(0, b)]).to(reps.device)
        return F.cross_entropy(sim, targets)


class SaliencyConsistencyLoss(nn.Module):
    """Penalise disagreement between explanation maps of two augmented views.

    The pair of inputs is run through a shared model. For each view we
    compute a differentiable 3D Grad-CAM (target = the model's predicted
    class on the *first* view). The two CAMs are downsampled to a common
    grid and compared with cosine distance.

    A *low* value of this loss means the model attends to the same
    structural regions under augmentation — which is exactly the
    *structural saliency consistency* property the report calls for.
    """

    def __init__(self, target_size: tuple[int, int, int] = (8, 12, 12)) -> None:
        super().__init__()
        self.target_size = target_size

    def forward(
        self,
        gradcam: GradCAM3D,
        x1: torch.Tensor,
        x2: torch.Tensor,
        target_class: int | None = None,
    ) -> torch.Tensor:
        cam1, used = gradcam.generate(x1, target_class=target_class, differentiable=True)  # (B, D, H, W)
        cam2, _ = gradcam.generate(x2, target_class=used, differentiable=True)

        # Downsample to common, smaller grid → tractable cosine distance
        cam1d = F.adaptive_avg_pool3d(cam1.unsqueeze(1), self.target_size).flatten(1)
        cam2d = F.adaptive_avg_pool3d(cam2.unsqueeze(1), self.target_size).flatten(1)
        cam1d = F.normalize(cam1d, dim=1)
        cam2d = F.normalize(cam2d, dim=1)
        # 1 - cos(sim) → in [0, 2]; clamp so it can't be negative due to fp errors
        return torch.clamp(1.0 - (cam1d * cam2d).sum(dim=1).mean(), min=0.0)


@dataclass
class CombinedLossOutput:
    total: torch.Tensor
    ce: torch.Tensor
    ntxent: torch.Tensor
    saliency: torch.Tensor


class CombinedLoss(nn.Module):
    """L = w_ce·CE  +  w_nt·NT-Xent  +  w_ssc·SaliencyConsistency

    The saliency term can be disabled cheaply (e.g. for the first few epochs)
    by setting ``w_ssc=0`` — it is the most expensive component.
    """

    def __init__(self, w_ce: float = 1.0, w_nt: float = 0.3, w_ssc: float = 0.2, temperature: float = 0.5) -> None:
        super().__init__()
        self.w_ce = w_ce
        self.w_nt = w_nt
        self.w_ssc = w_ssc
        self.ce = nn.CrossEntropyLoss()
        self.ntxent = NTXentLoss(temperature=temperature)
        self.sal = SaliencyConsistencyLoss()

    def forward(
        self,
        *,
        logits: torch.Tensor,
        labels: torch.Tensor,
        z1: torch.Tensor,
        z2: torch.Tensor,
        gradcam: GradCAM3D | None = None,
        x1: torch.Tensor | None = None,
        x2: torch.Tensor | None = None,
    ) -> CombinedLossOutput:
        ce = self.ce(logits, labels)
        nt = self.ntxent(z1, z2)
        if self.w_ssc > 0 and gradcam is not None and x1 is not None and x2 is not None:
            sal = self.sal(gradcam, x1, x2)
        else:
            sal = torch.zeros((), device=logits.device)
        total = self.w_ce * ce + self.w_nt * nt + self.w_ssc * sal
        return CombinedLossOutput(total=total, ce=ce, ntxent=nt, saliency=sal)
