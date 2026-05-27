"""Prediction endpoint: upload a CT scan, get classification + Grad-CAM + report."""
from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.core.config import get_settings
from app.core.exceptions import LungAIError
from app.core.logging import logger
from app.ml.inference.pipeline import get_pipeline
from app.schemas import PredictionResponse
from app.services.report import build_clinical_report
from app.utils.storage import (
    find_artifact_image,
    find_artifact_report,
    save_artifact_images,
    save_artifact_report,
    stage_upload,
)


router = APIRouter(prefix="/predict", tags=["inference"])


@router.post("", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...)) -> PredictionResponse:
    """Run end-to-end diagnosis on an uploaded CT scan.

    Accepts:
    - `.nii` / `.nii.gz` (preferred)
    - `.dcm` (single slice — full series should be zipped)
    - `.zip` containing a DICOM series or stack of `.png/.jpg` slices
    - `.png` / `.jpg` (treated as a single 2D slice, promoted to a thin volume)

    Returns the predicted class, probabilities, inference time, and URLs for
    visual artifacts (overlay images and a PDF report) that the client can
    fetch from `/artifacts/{artifact_id}/image/{name}` and
    `/artifacts/{artifact_id}/report`.
    """
    settings = get_settings()
    if file.size and file.size > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_upload_mb} MB upload limit.",
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")

    try:
        artifact_id, input_path = stage_upload(file.filename, data)
        logger.info("Predict request artifact={} path={}", artifact_id, input_path)
        pipe = get_pipeline()
        result, images = pipe.run(input_path=input_path, case_id=artifact_id)
    except LungAIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Inference failed: {}", exc)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    # Persist visual artifacts
    save_artifact_images(artifact_id, images)
    # Build and persist PDF report
    try:
        pdf_bytes = build_clinical_report(
            result=result,
            triptych_png=images["triptych"],
            montage_png=images.get("montage"),
        )
        save_artifact_report(artifact_id, pdf_bytes)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Report generation failed: {}", exc)

    base = str(request.base_url).rstrip("/")
    image_urls = {
        name: f"{base}/artifacts/{artifact_id}/image/{name}"
        for name in images.keys()
    }

    return PredictionResponse(
        case_id=result.case_id,
        predicted_class=result.predicted_class,
        predicted_index=result.predicted_index,
        confidence=result.confidence,
        probabilities=result.probabilities,
        inference_ms=result.inference_ms,
        num_slices=result.num_slices,
        target_slice_index=result.target_slice_index,
        explainability=result.explainability,
        metrics=result.metrics,
        artifact_id=artifact_id,
        images=image_urls,
    )


@router.get("/{artifact_id}/image/{name}", include_in_schema=False)
def artifact_image_legacy(artifact_id: str, name: str) -> FileResponse:
    """Legacy compatible path (clients may have stored it under /predict/...)."""
    return _serve_image(artifact_id, name)


def _serve_image(artifact_id: str, name: str) -> FileResponse:
    p = find_artifact_image(artifact_id, name)
    if p is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(p, media_type="image/png")
