"""File I/O and artifact storage helpers."""
from __future__ import annotations

import shutil
import uuid
import zipfile
from pathlib import Path

from app.core.config import get_settings
from app.core.exceptions import InvalidUploadError
from app.core.logging import logger


SAFE_SUFFIXES = {
    ".dcm", ".nii", ".gz", ".png", ".jpg", ".jpeg",
    ".tif", ".tiff", ".bmp", ".zip",
}


def _new_artifact_id() -> str:
    return uuid.uuid4().hex[:12]


def stage_upload(filename: str, data: bytes) -> tuple[str, Path]:
    """Save uploaded bytes to disk under a fresh artifact id.

    If the upload is a zip, extract it and return the extracted directory.
    Otherwise return the saved file path.

    Returns (artifact_id, input_path).
    """
    settings = get_settings()
    suffix = "".join(Path(filename).suffixes).lower()
    if not any(filename.lower().endswith(s) for s in SAFE_SUFFIXES):
        raise InvalidUploadError(
            f"Unsupported file type '{suffix}'. Allowed: DICOM (.dcm), NIfTI (.nii/.nii.gz), "
            "image stacks (.png/.jpg/.tif), or a .zip of any of these."
        )

    artifact_id = _new_artifact_id()
    base = settings.abs_path(settings.upload_dir) / artifact_id
    base.mkdir(parents=True, exist_ok=True)

    target = base / filename
    target.write_bytes(data)
    logger.info("Staged upload {} ({} bytes) -> {}", filename, len(data), target)

    # If zip, extract
    if filename.lower().endswith(".zip"):
        extract_dir = base / "extracted"
        extract_dir.mkdir(exist_ok=True)
        try:
            with zipfile.ZipFile(target, "r") as zf:
                # Defensive: only extract files; reject path traversal
                for member in zf.namelist():
                    if member.startswith("/") or ".." in member:
                        logger.warning("Skipping unsafe zip entry: {}", member)
                        continue
                    zf.extract(member, extract_dir)
        except zipfile.BadZipFile as exc:
            raise InvalidUploadError(f"Bad zip file: {exc}") from exc
        # If the zip contained one top-level folder, descend into it
        entries = [p for p in extract_dir.iterdir()]
        if len(entries) == 1 and entries[0].is_dir():
            return artifact_id, entries[0]
        return artifact_id, extract_dir

    return artifact_id, target


def artifact_dir(artifact_id: str, subdir: str = "outputs") -> Path:
    """Return (creating if needed) the per-artifact output directory."""
    settings = get_settings()
    p = settings.abs_path(settings.output_dir) / artifact_id
    if subdir:
        p = p / subdir
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_artifact_images(artifact_id: str, images: dict[str, bytes]) -> dict[str, Path]:
    """Persist a dict of name->PNG bytes to disk and return the resulting paths."""
    out_dir = artifact_dir(artifact_id, subdir="images")
    paths: dict[str, Path] = {}
    for name, data in images.items():
        p = out_dir / f"{name}.png"
        p.write_bytes(data)
        paths[name] = p
    return paths


def save_artifact_report(artifact_id: str, pdf_bytes: bytes) -> Path:
    """Persist a report PDF and return its path."""
    out_dir = artifact_dir(artifact_id, subdir="report")
    p = out_dir / "report.pdf"
    p.write_bytes(pdf_bytes)
    return p


def find_artifact_image(artifact_id: str, name: str) -> Path | None:
    """Resolve an image by name within an artifact's directory."""
    p = artifact_dir(artifact_id, subdir="images") / f"{name}.png"
    return p if p.exists() else None


def find_artifact_report(artifact_id: str) -> Path | None:
    p = artifact_dir(artifact_id, subdir="report") / "report.pdf"
    return p if p.exists() else None


def cleanup_artifact(artifact_id: str) -> None:
    """Delete an artifact's upload + outputs (used by maintenance jobs)."""
    settings = get_settings()
    for base in (settings.upload_dir, settings.output_dir):
        target = settings.abs_path(base) / artifact_id
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
