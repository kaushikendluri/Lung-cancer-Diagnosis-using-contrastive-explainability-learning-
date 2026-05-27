"""Dataset: thoracic CT volumes with optional ground-truth nodule masks.

Each ``__getitem__`` returns:
    (view1, view2, label, mask)
where ``view1`` and ``view2`` are independent augmentations of the same scan,
``label`` is an int class index, and ``mask`` is a per-voxel binary tensor (or
zeros when not available). This shape feeds both NT-Xent and CE losses in one
forward pass.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from app.core.logging import logger
from app.ml.preprocessing.augmentation import contrastive_pair
from app.ml.preprocessing.loader import Volume, load_nifti
from app.ml.preprocessing.transforms import preprocess_volume


CLASS_TO_IDX = {"normal": 0, "benign": 1, "malignant": 2}


class LungCTDataset(Dataset):
    """Loads NIfTI cases from a directory + labels.csv.

    Directory layout (the format produced by ``synthesize.py``):
        ``raw_dir/labels.csv`` (columns: case_id,label)
        ``raw_dir/<case_id>/volume.nii.gz``
        ``raw_dir/<case_id>/mask.nii.gz``   (optional, all-zeros for normals)
    """

    def __init__(
        self,
        raw_dir: Path,
        target_shape: tuple[int, int, int] = (96, 96, 64),
        hu_window: tuple[float, float] = (-1000.0, 400.0),
        augment: bool = True,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.target_shape = tuple(target_shape)
        self.hu_window = tuple(hu_window)
        self.augment = augment
        self.entries: list[tuple[str, str]] = []

        csv_path = self.raw_dir / "labels.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"labels.csv not found in {self.raw_dir}")

        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cid = row["case_id"].strip()
                lab = row["label"].strip().lower()
                if lab not in CLASS_TO_IDX:
                    logger.warning("Skipping unknown label '{}'", lab)
                    continue
                self.entries.append((cid, lab))
        logger.info("LungCTDataset loaded {} cases from {}", len(self.entries), self.raw_dir)

    def __len__(self) -> int:
        return len(self.entries)

    def _load_case(self, case_id: str) -> tuple[np.ndarray, np.ndarray | None]:
        case_dir = self.raw_dir / case_id
        vol_path = case_dir / "volume.nii.gz"
        mask_path = case_dir / "mask.nii.gz"
        vol = load_nifti(vol_path)

        normed, lung_mask = preprocess_volume(
            vol,
            target_shape=self.target_shape,
            hu_window=self.hu_window,
            do_lung_mask=False,  # synthetic data already isolates anatomy; speeds up dataset
        )

        gt_mask: np.ndarray | None = None
        if mask_path.exists():
            raw_mask = load_nifti(mask_path).array
            # Resize to target shape using nearest-neighbour
            from app.ml.preprocessing.transforms import resize_volume

            gt_mask = (resize_volume(raw_mask.astype(np.float32), self.target_shape, order=0) > 0.5).astype(
                np.float32
            )
        return normed, gt_mask

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        case_id, label = self.entries[idx]
        vol, gt_mask = self._load_case(case_id)

        if self.augment:
            rng = np.random.default_rng()
            v1, v2 = contrastive_pair(vol, rng)
        else:
            v1, v2 = vol.copy(), vol.copy()

        t1 = torch.from_numpy(v1).unsqueeze(0).float()  # (1, D, H, W)
        t2 = torch.from_numpy(v2).unsqueeze(0).float()
        gt_t = torch.from_numpy(gt_mask).float() if gt_mask is not None else torch.zeros_like(t1[0])

        return t1, t2, CLASS_TO_IDX[label], gt_t


def build_loaders(
    raw_dir: Path,
    target_shape: tuple[int, int, int],
    hu_window: tuple[float, float],
    batch_size: int,
    val_split: float = 0.15,
    test_split: float = 0.15,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Split the dataset into train / val / test loaders.

    The val/test loaders disable augmentation (deterministic evaluation).
    """
    base = LungCTDataset(raw_dir, target_shape=target_shape, hu_window=hu_window, augment=True)
    n = len(base)
    n_test = max(1, int(n * test_split))
    n_val = max(1, int(n * val_split))
    n_train = n - n_val - n_test
    if n_train <= 0:
        raise ValueError(f"Dataset too small ({n}) for split ratios.")
    train, val, test = random_split(base, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(seed))

    # The val/test datasets share the *same* base; we toggle augment off at the base level only
    # for those passes by wrapping `base` with a flag. Simpler: build separate non-augmented base.
    val_test_base = LungCTDataset(raw_dir, target_shape=target_shape, hu_window=hu_window, augment=False)
    # Re-index the subsets onto the non-augmented dataset
    val_indices = val.indices
    test_indices = test.indices
    val = torch.utils.data.Subset(val_test_base, val_indices)
    test = torch.utils.data.Subset(val_test_base, test_indices)

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val, batch_size=max(1, batch_size), shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test, batch_size=max(1, batch_size), shuffle=False, num_workers=num_workers)

    logger.info("Loaders built — train={} val={} test={}", len(train), len(val), len(test))
    return train_loader, val_loader, test_loader
