"""Explanation-quality metrics: Dice and IoU between a thresholded CAM and a ground-truth mask."""
from __future__ import annotations

import numpy as np


def _to_numpy(arr) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr)


def dice_score(cam, mask, threshold: float = 0.5) -> float:
    """Sørensen–Dice between a [0,1] CAM and a binary mask."""
    cam = _to_numpy(cam)
    mask = _to_numpy(mask) > 0.5
    cam_bin = cam > threshold
    inter = float(np.logical_and(cam_bin, mask).sum())
    denom = float(cam_bin.sum() + mask.sum())
    if denom == 0.0:
        return 1.0 if inter == 0.0 else 0.0
    return 2.0 * inter / denom


def iou_score(cam, mask, threshold: float = 0.5) -> float:
    """Intersection over Union between thresholded CAM and binary mask."""
    cam = _to_numpy(cam)
    mask = _to_numpy(mask) > 0.5
    cam_bin = cam > threshold
    inter = float(np.logical_and(cam_bin, mask).sum())
    union = float(np.logical_or(cam_bin, mask).sum())
    if union == 0.0:
        return 1.0 if inter == 0.0 else 0.0
    return inter / union
