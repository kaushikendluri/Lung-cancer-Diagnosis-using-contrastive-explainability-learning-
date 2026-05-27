"""Volumetric augmentations + SimCLR contrastive-pair generation."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, rotate


def _rand(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def augment_volume(volume: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply a random stack of volume augmentations.

    - flip on any axis
    - small in-plane rotation
    - random crop + pad
    - gaussian noise & brightness/contrast jitter
    - gaussian blur

    Operates on a single 3D float volume in [0, 1].
    """
    rng = rng or np.random.default_rng()
    v = volume.copy().astype(np.float32)

    # Random flips
    for axis in (0, 1, 2):
        if rng.random() < 0.4:
            v = np.flip(v, axis=axis).copy()

    # In-plane rotation (small)
    if rng.random() < 0.5:
        angle = _rand(rng, -10.0, 10.0)
        v = rotate(v, angle=angle, axes=(1, 2), reshape=False, order=1, mode="nearest").astype(np.float32)

    # Brightness / contrast
    if rng.random() < 0.6:
        contrast = _rand(rng, 0.8, 1.2)
        brightness = _rand(rng, -0.05, 0.05)
        v = np.clip(v * contrast + brightness, 0.0, 1.0).astype(np.float32)

    # Gaussian blur
    if rng.random() < 0.3:
        sigma = _rand(rng, 0.3, 1.0)
        v = gaussian_filter(v, sigma=sigma).astype(np.float32)

    # Gaussian noise
    if rng.random() < 0.3:
        v = np.clip(v + rng.normal(0, 0.02, v.shape).astype(np.float32), 0.0, 1.0)

    return v


def contrastive_pair(volume: np.ndarray, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Generate two independently-augmented views for SimCLR-style training."""
    rng = rng or np.random.default_rng()
    return augment_volume(volume, rng), augment_volume(volume, rng)
