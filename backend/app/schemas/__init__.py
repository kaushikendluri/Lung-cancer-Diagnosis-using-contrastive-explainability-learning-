"""Pydantic models for request/response shapes."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ProbabilityBreakdown(BaseModel):
    normal: float | None = None
    benign: float | None = None
    malignant: float | None = None


class PredictionResponse(BaseModel):
    case_id: str
    predicted_class: str
    predicted_index: int
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    inference_ms: float
    num_slices: int
    target_slice_index: int
    explainability: dict[str, Any]
    metrics: dict[str, float] = Field(default_factory=dict)
    artifact_id: str  # to fetch images and report
    images: dict[str, str]  # name -> URL


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    device: str
    classes: list[str]


class ModelInfoResponse(BaseModel):
    architecture: str
    num_parameters: int
    feature_dim: int
    input_shape: list[int]
    classes: list[str]
    checkpoint_path: str
    checkpoint_epoch: int | None = None


class ErrorResponse(BaseModel):
    error: str
    message: str
