"""Volume transforms: HU windowing, lung segmentation, resampling, normalization."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, label, zoom
from skimage.measure import regionprops
from skimage.morphology import disk

from app.ml.preprocessing.loader import Volume


# --------------------------------------------------------------------- HU window
def hu_window_normalize(volume: np.ndarray, lo: float = -1000.0, hi: float = 400.0) -> np.ndarray:
    """Clip to a Hounsfield Unit window and scale to [0, 1]."""
    v = np.clip(volume, lo, hi)
    v = (v - lo) / max(hi - lo, 1e-6)
    return v.astype(np.float32)


def minmax_normalize(volume: np.ndarray) -> np.ndarray:
    """Generic min-max normalize for non-HU images (e.g. PNG slice stacks)."""
    v = volume.astype(np.float32)
    vmin, vmax = float(v.min()), float(v.max())
    if vmax - vmin < 1e-6:
        return np.zeros_like(v)
    return (v - vmin) / (vmax - vmin)


# --------------------------------------------------------------------- Lung segmentation
def _segment_lung_slice(slice_hu: np.ndarray, threshold: float = -320.0) -> np.ndarray:
    """Segment lung region on a single 2D HU slice.

    Pipeline: threshold air (<-320 HU) → drop background-connected components
    → fill holes → morphological closing. Returns a boolean mask.
    """
    binary = slice_hu < threshold

    # Remove the slice border (= patient table / air outside body)
    labels, n = label(binary)
    if n == 0:
        return np.zeros_like(binary, dtype=bool)

    # Border-touching components are background air
    border_labels = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
    border_labels.discard(0)
    mask = np.isin(labels, list(border_labels), invert=True) & binary

    # Keep the two largest interior components (left + right lung)
    inner_labels, inner_n = label(mask)
    if inner_n == 0:
        return np.zeros_like(binary, dtype=bool)
    props = regionprops(inner_labels)
    props.sort(key=lambda p: p.area, reverse=True)
    keep = {p.label for p in props[:2]}
    mask = np.isin(inner_labels, list(keep))

    # Close and fill
    mask = binary_closing(mask, structure=disk(3))
    mask = binary_fill_holes(mask)
    return mask.astype(bool)


def lung_segment_mask(volume_hu: np.ndarray, threshold: float = -320.0) -> np.ndarray:
    """Produce a 3D boolean lung mask. ``volume_hu`` must be in Hounsfield Units."""
    mask = np.zeros_like(volume_hu, dtype=bool)
    for i in range(volume_hu.shape[0]):
        mask[i] = _segment_lung_slice(volume_hu[i], threshold=threshold)
    return mask


def apply_lung_mask(volume_norm: np.ndarray, mask: np.ndarray, background: float = 0.0) -> np.ndarray:
    """Multiply normalized volume by mask, replacing outside with ``background``."""
    out = volume_norm.copy()
    out[~mask] = background
    return out


# --------------------------------------------------------------------- Resampling
def resize_volume(volume: np.ndarray, target_shape: tuple[int, int, int], order: int = 1) -> np.ndarray:
    """Resize a 3D volume to ``(D, H, W) = target_shape`` using spline interpolation."""
    cur = np.asarray(volume.shape, dtype=np.float64)
    tgt = np.asarray(target_shape, dtype=np.float64)
    factors = tgt / cur
    out = zoom(volume, zoom=factors, order=order, mode="nearest")
    # zoom can produce shape off-by-one; pad/crop to exactness
    out = _exact_resize(out, target_shape)
    return out.astype(np.float32)


def _exact_resize(arr: np.ndarray, target: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros(target, dtype=arr.dtype)
    s = tuple(min(a, t) for a, t in zip(arr.shape, target))
    out[: s[0], : s[1], : s[2]] = arr[: s[0], : s[1], : s[2]]
    return out


# --------------------------------------------------------------------- End-to-end
def preprocess_volume(
    vol: Volume,
    target_shape: tuple[int, int, int] = (96, 96, 64),
    hu_window: tuple[float, float] = (-1000.0, 400.0),
    do_lung_mask: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Full preprocessing chain.

    Returns ``(normalized_volume, lung_mask_or_None)``, both shaped ``target_shape``.
    """
    arr = vol.array
    mask = None

    if vol.is_hu:
        if do_lung_mask:
            mask = lung_segment_mask(arr)
        normed = hu_window_normalize(arr, lo=hu_window[0], hi=hu_window[1])
        if mask is not None:
            normed = apply_lung_mask(normed, mask, background=0.0)
    else:
        # Non-HU intensity (PNG/JPG stacks): just minmax normalize
        normed = minmax_normalize(arr)

    # Resize both to target shape
    normed = resize_volume(normed, target_shape, order=1)
    if mask is not None:
        # nearest-neighbor for binary mask
        mask = resize_volume(mask.astype(np.float32), target_shape, order=0).astype(bool)

    return normed, mask
