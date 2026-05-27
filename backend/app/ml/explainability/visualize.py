"""Visualization helpers — Grad-CAM overlay, triptych (orig | mask | cam), and volume montage."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _to_uint8(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    if img.max() <= 1.5:
        img = img * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)


def overlay_heatmap_on_slice(slice_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Return an RGB uint8 overlay of a JET-colored heatmap on a grayscale slice."""
    base = _to_uint8(slice_img)
    if base.ndim == 2:
        base_rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    else:
        base_rgb = base
    hm = _to_uint8(heatmap)
    if hm.shape[:2] != base_rgb.shape[:2]:
        hm = cv2.resize(hm, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    blend = cv2.addWeighted(base_rgb, 1 - alpha, hm_color, alpha, 0)
    return cv2.cvtColor(blend, cv2.COLOR_BGR2RGB)


def _pick_central_slice(volume: np.ndarray, cam: np.ndarray | None = None) -> int:
    """Choose the most informative axial slice for overview.

    If a CAM is given, return the slice with the highest cam intensity sum.
    Otherwise return the central slice.
    """
    if cam is not None:
        return int(np.argmax(cam.sum(axis=(1, 2))))
    return volume.shape[0] // 2


def create_triptych(
    volume: np.ndarray,
    cam: np.ndarray,
    mask: np.ndarray | None = None,
    slice_idx: int | None = None,
    save_path: Path | None = None,
) -> bytes:
    """Render an Original | Mask | Grad-CAM Overlay figure as PNG bytes (also saved if path given)."""
    if slice_idx is None:
        slice_idx = _pick_central_slice(volume, cam)

    img = volume[slice_idx]
    hm = cam[slice_idx]
    msk = mask[slice_idx] if mask is not None else np.zeros_like(img)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title(f"CT slice {slice_idx}")
    axes[0].axis("off")

    axes[1].imshow(msk, cmap="gray")
    axes[1].set_title("Ground-truth mask" if mask is not None else "(no mask)")
    axes[1].axis("off")

    axes[2].imshow(overlay_heatmap_on_slice(img, hm))
    axes[2].set_title("Grad-CAM overlay")
    axes[2].axis("off")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    png = buf.getvalue()
    if save_path is not None:
        Path(save_path).write_bytes(png)
    return png


def render_volume_montage(volume: np.ndarray, cam: np.ndarray | None = None, cols: int = 4) -> bytes:
    """Render an evenly-spaced grid of axial slices (optionally with CAM overlay)."""
    n = min(volume.shape[0], 8)
    idxs = np.linspace(0, volume.shape[0] - 1, n).astype(int)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_2d(axes).flatten()
    for ax, i in zip(axes, idxs):
        if cam is not None:
            ax.imshow(overlay_heatmap_on_slice(volume[i], cam[i]))
        else:
            ax.imshow(volume[i], cmap="gray")
        ax.set_title(f"z={i}")
        ax.axis("off")
    for ax in axes[len(idxs):]:
        ax.axis("off")
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
