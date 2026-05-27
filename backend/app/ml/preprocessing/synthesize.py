"""Synthetic CT-volume generator.

Generates physically-plausible thoracic CT volumes for three classes
(normal / benign / malignant). It is not meant for medical use; it exists so
the full pipeline can be exercised end-to-end without the LIDC-IDRI dataset.

Each case produces a NIfTI volume in HU and a ground-truth nodule mask.

Usage:
    python -m app.ml.preprocessing.synthesize --num 60 --out data/raw
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from app.core.logging import logger, setup_logging


# HU reference values
HU_AIR = -1000
HU_LUNG_PARENCHYMA = -800
HU_SOFT_TISSUE = 40
HU_FAT = -80
HU_BONE = 700
HU_NODULE_BENIGN = -100   # ground-glass / partly solid
HU_NODULE_MALIGNANT = 60  # solid, denser


def _make_chest_volume(shape: tuple[int, int, int], rng: np.random.Generator) -> np.ndarray:
    """Build an air→soft-tissue→lung-cavity→spine layered phantom in HU."""
    d, h, w = shape
    vol = np.full(shape, fill_value=HU_AIR, dtype=np.float32)

    cz, cy, cx = d / 2.0, h / 2.0, w / 2.0
    zz, yy, xx = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")

    # Outer chest wall: large ellipsoid of soft tissue
    chest_a, chest_b, chest_c = d * 0.45, h * 0.40, w * 0.45
    chest = (((zz - cz) / chest_a) ** 2 + ((yy - cy) / chest_b) ** 2 + ((xx - cx) / chest_c) ** 2) <= 1.0
    vol[chest] = HU_SOFT_TISSUE + rng.normal(0, 15, chest.sum()).astype(np.float32)

    # Two lung cavities (left & right): smaller ellipsoids
    for sign in (-1, 1):
        lc_x = cx + sign * (w * 0.18)
        lung = (
            ((zz - cz) / (d * 0.38)) ** 2
            + ((yy - cy * 1.02) / (h * 0.30)) ** 2
            + ((xx - lc_x) / (w * 0.16)) ** 2
        ) <= 1.0
        vol[lung] = HU_LUNG_PARENCHYMA + rng.normal(0, 30, lung.sum()).astype(np.float32)

    # Spine bone in the back
    spine = (((yy - cy) / (h * 0.12)) ** 2 + ((xx - cx) / (w * 0.07)) ** 2) <= 1.0
    spine = spine & (zz > d * 0.15) & (zz < d * 0.85) & (yy > cy + h * 0.10)
    vol[spine] = HU_BONE + rng.normal(0, 50, spine.sum()).astype(np.float32)

    return vol


def _add_nodule(
    vol: np.ndarray,
    rng: np.random.Generator,
    hu_value: float,
    radius: float,
) -> np.ndarray:
    """Add a single spherical nodule inside a lung cavity. Returns its binary mask."""
    d, h, w = vol.shape
    # Pick a location inside one of the lung regions: x near center ± offset
    sign = rng.choice([-1, 1])
    nx = w / 2.0 + sign * rng.uniform(w * 0.10, w * 0.22)
    ny = h / 2.0 + rng.uniform(-h * 0.10, h * 0.10)
    nz = d / 2.0 + rng.uniform(-d * 0.25, d * 0.25)

    zz, yy, xx = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
    dist2 = (zz - nz) ** 2 + (yy - ny) ** 2 + (xx - nx) ** 2
    mask = dist2 <= radius**2
    # Soft falloff to look more realistic
    softness = np.clip(1.0 - np.sqrt(dist2) / (radius + 1e-6), 0.0, 1.0)
    vol[:] = vol * (1.0 - softness) + hu_value * softness
    return mask


def synthesize_case(
    label: str,
    shape: tuple[int, int, int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one case. Returns (hu_volume, nodule_mask). For 'normal' the mask is all-zeros."""
    vol = _make_chest_volume(shape, rng)
    mask = np.zeros(shape, dtype=np.uint8)

    if label == "normal":
        pass
    elif label == "benign":
        # 1-2 small, low-density nodules
        for _ in range(rng.integers(1, 3)):
            r = rng.uniform(2.5, 4.5)
            m = _add_nodule(vol, rng, HU_NODULE_BENIGN, r)
            mask = mask | m.astype(np.uint8)
    elif label == "malignant":
        # 1-3 larger, denser nodules
        for _ in range(rng.integers(1, 4)):
            r = rng.uniform(4.5, 8.0)
            m = _add_nodule(vol, rng, HU_NODULE_MALIGNANT, r)
            mask = mask | m.astype(np.uint8)
    else:
        raise ValueError(f"Unknown label: {label}")

    # Mild Gaussian noise
    vol = vol + rng.normal(0, 8.0, vol.shape).astype(np.float32)
    return vol, mask


def save_nifti(volume_hu: np.ndarray, out_path: Path) -> None:
    img = sitk.GetImageFromArray(volume_hu.astype(np.float32))
    img.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(img, str(out_path))


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Synthesize CT cases for LungAI.")
    parser.add_argument("--num", type=int, default=60, help="Total number of cases (split evenly across classes).")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--shape", type=int, nargs=3, default=[64, 96, 96], help="D H W")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels.csv").write_text("case_id,label\n", encoding="utf-8")

    classes = ["normal", "benign", "malignant"]
    per_class = max(1, args.num // 3)
    total = per_class * 3
    logger.info("Generating {} synthetic cases ({} per class) -> {}", total, per_class, out)

    rows: list[str] = []
    counter = 0
    for label in classes:
        for i in range(per_class):
            case_id = f"case_{counter:04d}_{label}"
            vol, mask = synthesize_case(label, tuple(args.shape), rng)
            case_dir = out / case_id
            case_dir.mkdir(exist_ok=True)
            save_nifti(vol, case_dir / "volume.nii.gz")
            save_nifti(mask.astype(np.float32), case_dir / "mask.nii.gz")
            rows.append(f"{case_id},{label}")
            counter += 1

    with (out / "labels.csv").open("a", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    logger.info("Done. Labels CSV: {}", out / "labels.csv")


if __name__ == "__main__":
    main()
