"""Health and model info endpoints."""
from __future__ import annotations

import torch
from fastapi import APIRouter, HTTPException

from app import __version__
from app.core.config import get_settings
from app.ml.inference.pipeline import get_pipeline
from app.schemas import HealthResponse, ModelInfoResponse


router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    """Lightweight liveness probe + model-readiness check."""
    settings = get_settings()
    cfg = settings.load_infer_cfg()
    model_loaded = True
    try:
        get_pipeline()
    except Exception:  # noqa: BLE001
        model_loaded = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return HealthResponse(
        status="ok",
        version=__version__,
        model_loaded=model_loaded,
        device=device,
        classes=cfg.get("class_names", ["normal", "benign", "malignant"]),
    )


@router.get("/model/info", response_model=ModelInfoResponse, tags=["meta"])
def model_info() -> ModelInfoResponse:
    """Return architecture metadata for the currently loaded model."""
    try:
        pipe = get_pipeline()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=str(exc))
    n_params = int(sum(p.numel() for p in pipe.model.parameters()))
    return ModelInfoResponse(
        architecture="LungNet (3D ResNet-18 + Global Context Attention + SimCLR head)",
        num_parameters=n_params,
        feature_dim=pipe.model.feature_dim,
        input_shape=[1, *list(pipe.target_shape)],
        classes=pipe.class_names,
        checkpoint_path=str(pipe.checkpoint_path),
        checkpoint_epoch=None,
    )
