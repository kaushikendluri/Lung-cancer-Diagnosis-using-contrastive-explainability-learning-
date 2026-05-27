"""Evaluation pipeline.

Computes:
- Classification: accuracy, precision/recall/F1 (per-class and macro), ROC-AUC (OvR),
  confusion matrix.
- Explainability: average Dice and IoU between Grad-CAM and ground-truth masks
  (skipping cases with no nodule mask).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from app.core.logging import logger
from app.ml.explainability.gradcam3d import GradCAM3D
from app.ml.explainability.metrics import dice_score, iou_score


@dataclass
class EvaluationReport:
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)
    roc_auc_ovr: float | None = None
    confusion_matrix: list[list[int]] = field(default_factory=list)
    dice_mean: float | None = None
    iou_mean: float | None = None
    num_samples: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@torch.no_grad()
def _predict_all(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys: list[int] = []
    yhats: list[int] = []
    probs: list[np.ndarray] = []
    for v1, _v2, y, _mask in loader:
        v1 = v1.to(device)
        out = model(v1)
        p = torch.softmax(out["logits"], dim=1).cpu().numpy()
        probs.append(p)
        yhats.extend(p.argmax(axis=1).tolist())
        ys.extend(y.numpy().tolist() if hasattr(y, "numpy") else list(y))
    return np.array(ys), np.array(yhats), np.concatenate(probs, axis=0)


def _evaluate_explainability(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_cases: int = 20,
) -> tuple[float | None, float | None]:
    """Average Dice/IoU between Grad-CAM and ground-truth masks."""
    cam = GradCAM3D(model)
    try:
        dices: list[float] = []
        ious: list[float] = []
        seen = 0
        for v1, _v2, y, mask in loader:
            v1 = v1.to(device)
            # Skip samples whose mask is empty (e.g. normals)
            for b in range(v1.size(0)):
                if mask[b].sum() < 1.0:
                    continue
                heat, _ = cam.generate(v1[b : b + 1], target_class=int(y[b].item()))
                heat_np = heat[0].cpu().numpy()
                m_np = mask[b].numpy()
                dices.append(dice_score(heat_np, m_np))
                ious.append(iou_score(heat_np, m_np))
                seen += 1
                if seen >= max_cases:
                    break
            if seen >= max_cases:
                break
    finally:
        cam.close()

    if not dices:
        return None, None
    return float(np.mean(dices)), float(np.mean(ious))


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    class_names: list[str],
    device: torch.device,
    explainability: bool = True,
) -> EvaluationReport:
    """Run full evaluation."""
    y, yhat, probs = _predict_all(model, loader, device)
    n = int(len(y))
    if n == 0:
        logger.warning("Empty evaluation set!")
        return EvaluationReport(accuracy=0, macro_precision=0, macro_recall=0, macro_f1=0)

    acc = float((y == yhat).mean())
    p = float(precision_score(y, yhat, average="macro", zero_division=0))
    r = float(recall_score(y, yhat, average="macro", zero_division=0))
    f1 = float(f1_score(y, yhat, average="macro", zero_division=0))

    per_class: dict[str, dict[str, float]] = {}
    if len(class_names) >= 2:
        labels_range = list(range(len(class_names)))
        prec = precision_score(y, yhat, average=None, labels=labels_range, zero_division=0)
        rec = recall_score(y, yhat, average=None, labels=labels_range, zero_division=0)
        f1c = f1_score(y, yhat, average=None, labels=labels_range, zero_division=0)
        for i, name in enumerate(class_names):
            per_class[name] = {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1c[i]),
                "support": int((y == i).sum()),
            }

    roc: float | None = None
    try:
        if len(np.unique(y)) > 1:
            roc = float(roc_auc_score(y, probs, multi_class="ovr"))
    except Exception as exc:
        logger.warning("ROC-AUC could not be computed: {}", exc)

    cm = confusion_matrix(y, yhat, labels=list(range(len(class_names))))

    dice = iou = None
    if explainability:
        dice, iou = _evaluate_explainability(model, loader, device)

    rep = EvaluationReport(
        accuracy=acc,
        macro_precision=p,
        macro_recall=r,
        macro_f1=f1,
        per_class=per_class,
        roc_auc_ovr=roc,
        confusion_matrix=cm.tolist(),
        dice_mean=dice,
        iou_mean=iou,
        num_samples=n,
    )
    logger.info(
        "Eval: acc={:.3f} f1={:.3f} roc_auc={} dice={} iou={}",
        acc,
        f1,
        f"{roc:.3f}" if roc is not None else "-",
        f"{dice:.3f}" if dice is not None else "-",
        f"{iou:.3f}" if iou is not None else "-",
    )
    return rep
