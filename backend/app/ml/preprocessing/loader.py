"""Medical image loaders.

Supports four input modes:
1. DICOM series — a directory of `.dcm` files (one slice each), assembled into a 3D volume
   ordered by ImagePositionPatient and converted to Hounsfield Units via rescale slope/intercept.
2. NIfTI — a single `.nii` or `.nii.gz` file (already a 3D volume).
3. Image stack — a directory of `.png`/`.jpg` slices (intensities in [0,255], treated as
   pre-extracted CT slices — the simple format used by the original reference repository).
4. Single 2D image — a `.png`/`.jpg` which is promoted to a thin 3D volume.

All loaders return a `Volume` dataclass: `{array: np.ndarray (D,H,W) float32, spacing: (z,y,x),
is_hu: bool, source: Path, source_kind: str}`.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable

import numpy as np

from app.core.exceptions import InvalidUploadError, UnsupportedFormatError
from app.core.logging import logger


class SupportedFormats(str, Enum):
    DICOM_SERIES = "dicom_series"
    NIFTI = "nifti"
    IMAGE_STACK = "image_stack"
    IMAGE_2D = "image_2d"


@dataclass
class Volume:
    """3D volume with metadata."""

    array: np.ndarray  # (D, H, W) float32
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)  # z, y, x in mm
    is_hu: bool = False
    source: Path | None = None
    source_kind: SupportedFormats = SupportedFormats.IMAGE_STACK

    def __post_init__(self) -> None:
        if self.array.ndim != 3:
            raise ValueError(f"Volume must be 3D, got shape {self.array.shape}")
        if self.array.dtype != np.float32:
            self.array = self.array.astype(np.float32)


# ----------------------------------------------------------------------- DICOM
def load_dicom_series(directory: Path) -> Volume:
    """Load a directory of DICOM slices into an HU-calibrated 3D volume."""
    import pydicom

    directory = Path(directory)
    dcm_files = sorted([p for p in directory.rglob("*") if p.suffix.lower() in {".dcm", ""}])
    # Filter readable DICOMs
    slices: list = []
    for fp in dcm_files:
        try:
            ds = pydicom.dcmread(str(fp), stop_before_pixels=False)
            if not hasattr(ds, "PixelData"):
                continue
            slices.append(ds)
        except Exception:
            continue

    if not slices:
        raise InvalidUploadError(f"No readable DICOM files found in {directory}")

    # Sort by ImagePositionPatient z (fallback to InstanceNumber)
    def _zkey(ds):
        try:
            return float(ds.ImagePositionPatient[2])
        except Exception:
            return float(getattr(ds, "InstanceNumber", 0))

    slices.sort(key=_zkey)

    pixel_arrays = []
    for ds in slices:
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept  # → HU
        pixel_arrays.append(arr)

    volume = np.stack(pixel_arrays, axis=0)

    # Spacing: pixel spacing (y,x) + slice thickness (z)
    first = slices[0]
    try:
        py, px = (float(v) for v in first.PixelSpacing)
    except Exception:
        py = px = 1.0
    try:
        pz = float(first.SliceThickness)
    except Exception:
        # Fall back to difference between first two slice positions
        if len(slices) > 1:
            try:
                pz = abs(_zkey(slices[1]) - _zkey(slices[0]))
            except Exception:
                pz = 1.0
        else:
            pz = 1.0

    logger.info("Loaded DICOM series: {} slices, spacing=({:.2f},{:.2f},{:.2f}) mm", len(slices), pz, py, px)
    return Volume(array=volume, spacing=(pz, py, px), is_hu=True, source=directory, source_kind=SupportedFormats.DICOM_SERIES)


# ----------------------------------------------------------------------- NIfTI
def load_nifti(filepath: Path) -> Volume:
    """Load a `.nii` / `.nii.gz` file."""
    import SimpleITK as sitk

    img = sitk.ReadImage(str(filepath))
    array = sitk.GetArrayFromImage(img).astype(np.float32)  # (z, y, x)
    if array.ndim == 4:
        # Some NIfTI files store a 4th singleton dim (channels/time); squeeze it
        array = array.squeeze()
    if array.ndim != 3:
        raise InvalidUploadError(f"NIfTI must be 3D, got shape {array.shape}")
    sx, sy, sz = img.GetSpacing()  # SITK returns (x,y,z)
    # Heuristic: NIfTIs from CT pipelines usually carry HU
    is_hu = float(array.min()) < -200.0
    return Volume(array=array, spacing=(sz, sy, sx), is_hu=is_hu, source=Path(filepath), source_kind=SupportedFormats.NIFTI)


# ----------------------------------------------------------------------- Image stack
def load_image_stack(directory: Path, exts: Iterable[str] = (".png", ".jpg", ".jpeg", ".tif", ".tiff")) -> Volume:
    """Stack 2D grayscale slices in a directory into a 3D volume.

    Slices are sorted alphabetically — name them ``slice_001.png``, ``slice_002.png``, etc.
    """
    import cv2

    directory = Path(directory)
    files = sorted([p for p in directory.iterdir() if p.suffix.lower() in set(exts)])
    if not files:
        raise InvalidUploadError(f"No image files found in {directory}")
    slices = []
    for fp in files:
        img = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
        if img is None:
            logger.warning("Could not read {}", fp)
            continue
        slices.append(img.astype(np.float32))
    if not slices:
        raise InvalidUploadError(f"No readable images in {directory}")
    # Pad to common HxW (use first slice as ref)
    h0, w0 = slices[0].shape
    norm = []
    for s in slices:
        if s.shape != (h0, w0):
            s = cv2.resize(s, (w0, h0), interpolation=cv2.INTER_LINEAR)
        norm.append(s)
    volume = np.stack(norm, axis=0)
    return Volume(array=volume, spacing=(1.0, 1.0, 1.0), is_hu=False, source=directory, source_kind=SupportedFormats.IMAGE_STACK)


# ----------------------------------------------------------------------- 2D fallback
def load_image_2d(filepath: Path, depth: int = 8) -> Volume:
    """Promote a single 2D PNG/JPG to a pseudo-3D volume by tiling along depth.

    Used for the simplified 2D educational mode (matches the original reference repo).
    """
    import cv2

    img = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise InvalidUploadError(f"Could not read image {filepath}")
    img = img.astype(np.float32)
    # Tile along depth so downstream 3D models still work; spatial info is preserved.
    volume = np.repeat(img[None, ...], depth, axis=0)
    return Volume(array=volume, spacing=(1.0, 1.0, 1.0), is_hu=False, source=Path(filepath), source_kind=SupportedFormats.IMAGE_2D)


# ----------------------------------------------------------------------- Dispatcher
def load_volume(path: Path) -> Volume:
    """Auto-detect format and load. ``path`` may be a file or directory."""
    path = Path(path)
    if not path.exists():
        raise InvalidUploadError(f"Path does not exist: {path}")

    if path.is_dir():
        # Decide DICOM vs image-stack by looking inside
        files = [p for p in path.iterdir() if p.is_file()]
        dicom_like = [p for p in files if p.suffix.lower() == ".dcm"]
        if dicom_like:
            return load_dicom_series(path)
        return load_image_stack(path)

    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        return load_nifti(path)
    if suffix.endswith(".dcm"):
        # Single DICOM — treat as series of one
        return load_dicom_series(path.parent)
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        return load_image_2d(path)
    raise UnsupportedFormatError(f"Unsupported file format: {path.suffix}")
