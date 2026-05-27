"""Endpoints for fetching artifacts (images, PDF reports) tied to a prediction."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.utils.storage import find_artifact_image, find_artifact_report


router = APIRouter(prefix="/artifacts", tags=["artifacts"])


@router.get("/{artifact_id}/image/{name}", response_class=FileResponse)
def get_artifact_image(artifact_id: str, name: str) -> FileResponse:
    """Return a PNG visualization (e.g. ``triptych``, ``cam_central``)."""
    p = find_artifact_image(artifact_id, name)
    if p is None:
        raise HTTPException(status_code=404, detail=f"Artifact image '{name}' not found.")
    return FileResponse(p, media_type="image/png")


@router.get("/{artifact_id}/report", response_class=FileResponse)
def get_artifact_report(artifact_id: str) -> FileResponse:
    """Download the per-case PDF clinical report."""
    p = find_artifact_report(artifact_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(
        p,
        media_type="application/pdf",
        filename=f"lungai_report_{artifact_id}.pdf",
    )
