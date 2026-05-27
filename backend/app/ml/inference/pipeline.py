"""End-to-end inference pipeline.

Lazy-loads the best checkpoint, exposes a single ``run(path)`` method that
returns prediction + explainability outputs as both Python objects and
PNG bytes ready to be served from an API.

A module-level singleton (``get_pipeline()``) is provided so the FastAPI
app reuses one loaded model.
"""
from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.core.config import get_settings
from app.core.exceptions import InferenceError, ModelNotReadyError
from app.core.logging import logger
from app.ml.explainability.gradcam3d import GradCAM3D
from app.ml.explainability.metrics import dice_score, iou_score
from app.ml.explainability.visualize import (
    create_triptych,
    overlay_heatmap_on_slice,
    render_volume_montage,
)
from app.ml.models.lungnet import build_model
from app.ml.preprocessing.loader import Volume, load_volume
from app.ml.preprocessing.transforms import preprocess_volume

import cv2


@dataclass
class PredictionResult:
    case_id: str
    predicted_class: str
    predicted_index: int
    confidence: float
    probabilities: dict[str, float]
    inference_ms: float
    num_slices: int
    target_slice_index: int
    explainability: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)


class InferencePipeline:
    """One-shot, thread-safe inference + explainability."""

    def __init__(self, infer_cfg: dict, checkpoint_path: Path) -> None:
        self.cfg = infer_cfg
        self.checkpoint_path = Path(checkpoint_path)
        self.device = self._resolve_device(infer_cfg.get("device", "auto"))
        self.class_names: list[str] = infer_cfg.get("class_names", ["normal", "benign", "malignant"])
        self.target_shape: tuple[int, int, int] = tuple(infer_cfg.get("image_size", [96, 96, 64]))
        self.hu_window: tuple[float, float] = tuple(infer_cfg.get("hu_window", [-1000, 400]))

        self.model = self._load_model()
        self.model.eval()
        self._lock = threading.Lock()
        self._gradcam: GradCAM3D | None = None  # built lazily

    # --------------------- loading
    @staticmethod
    def _resolve_device(pref: str) -> torch.device:
        if pref == "cuda":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if pref == "cpu":
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_model(self) -> torch.nn.Module:
        if not self.checkpoint_path.exists():
            raise ModelNotReadyError(
                f"Checkpoint not found at {self.checkpoint_path}. Train the model first "
                "(python -m app.ml.training.train --quick)."
            )
        try:
            ck = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        except Exception as exc:  # noqa: BLE001
            raise InferenceError(f"Failed to load checkpoint: {exc}") from exc

        ck_cfg = ck.get("config") if isinstance(ck.get("config"), dict) else {}
        model_cfg = ck_cfg.get("model", {}) if ck_cfg else {}
        model = build_model(model_cfg)
        model.load_state_dict(ck["model"], strict=False)
        model.to(self.device)

        # Prefer the training-time input shape (and HU window + class names)
        # so that inference matches the model's learned receptive field.
        if ck_cfg:
            data_cfg = ck_cfg.get("data", {})
            if "image_size" in data_cfg:
                self.target_shape = tuple(data_cfg["image_size"])
                logger.info("Using checkpoint image_size: {}", self.target_shape)
            if "hu_window" in data_cfg:
                self.hu_window = tuple(data_cfg["hu_window"])
            if "class_names" in data_cfg:
                self.class_names = list(data_cfg["class_names"])

        logger.info("Loaded checkpoint from {} (epoch {})", self.checkpoint_path, ck.get("epoch", "?"))
        return model

    # --------------------- inference
    def _get_gradcam(self) -> GradCAM3D:
        if self._gradcam is None:
            self._gradcam = GradCAM3D(self.model)
        return self._gradcam

    def preprocess(self, vol: Volume) -> tuple[np.ndarray, np.ndarray | None]:
        return preprocess_volume(
            vol,
            target_shape=self.target_shape,
            hu_window=self.hu_window,
            do_lung_mask=vol.is_hu,
        )

    def run(self, input_path: Path, case_id: str | None = None, gt_mask: np.ndarray | None = None) -> tuple[PredictionResult, dict[str, bytes]]:
        """Full pipeline. ``input_path`` may be a file or a DICOM directory.

        Returns ``(result, images)`` where ``images`` is a dict of PNG byte buffers
        keyed by name (``triptych``, ``montage``, ``cam_central``, ``original_central``).
        """
        start = time.time()
        with self._lock:
            vol = load_volume(input_path)
            case_id = case_id or input_path.stem
            normed, _ = self.preprocess(vol)
            x = torch.from_numpy(normed).float().unsqueeze(0).unsqueeze(0).to(self.device)  # (1,1,D,H,W)

            # Prediction
            with torch.no_grad():
                out = self.model(x)
                probs = torch.softmax(out["logits"], dim=1)[0].cpu().numpy()
            pred_idx = int(probs.argmax())
            pred_class = self.class_names[pred_idx]
            confidence = float(probs[pred_idx])

            # Grad-CAM
            cam_tensor, _ = self._get_gradcam().generate(x, target_class=pred_idx)
            cam = cam_tensor[0].cpu().numpy()  # (D, H, W)

            # Resize GT mask to match if needed
            if gt_mask is not None and gt_mask.shape != cam.shape:
                from app.ml.preprocessing.transforms import resize_volume
                gt_mask = (resize_volume(gt_mask.astype(np.float32), self.target_shape, order=0) > 0.5).astype(np.float32)

            target_slice = int(np.argmax(cam.sum(axis=(1, 2))))

            # Build visualizations
            images: dict[str, bytes] = {}
            images["triptych"] = create_triptych(normed, cam, mask=gt_mask, slice_idx=target_slice)
            images["montage"] = render_volume_montage(normed, cam=cam)
            # individual PNGs for the UI
            images["original_central"] = _png_from_slice(normed[target_slice])
            images["cam_central"] = _png_from_overlay(normed[target_slice], cam[target_slice])
            images["heatmap_central"] = _png_from_heatmap_only(cam[target_slice])

            metrics: dict[str, float] = {}
            if gt_mask is not None and gt_mask.sum() > 0:
                metrics["dice"] = round(dice_score(cam, gt_mask), 4)
                metrics["iou"] = round(iou_score(cam, gt_mask), 4)

            result = PredictionResult(
                case_id=case_id,
                predicted_class=pred_class,
                predicted_index=pred_idx,
                confidence=round(confidence, 4),
                probabilities={name: round(float(p), 4) for name, p in zip(self.class_names, probs)},
                inference_ms=round((time.time() - start) * 1000, 1),
                num_slices=int(normed.shape[0]),
                target_slice_index=target_slice,
                explainability={
                    "method": "Grad-CAM-3D",
                    "target_layer": "encoder.layer4",
                    "consistency_learning": "Structural Saliency Consistency (contrastive)",
                },
                metrics=metrics,
            )
            return result, images


# --------------------- helpers
def _png_from_slice(slice2d: np.ndarray) -> bytes:
    img = np.clip(slice2d * 255.0, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise InferenceError("Failed to encode slice PNG.")
    return buf.tobytes()


def _png_from_overlay(slice2d: np.ndarray, cam_slice: np.ndarray) -> bytes:
    rgb = overlay_heatmap_on_slice(slice2d, cam_slice)
    # rgb is RGB uint8 (H, W, 3); cv2 wants BGR
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise InferenceError("Failed to encode overlay PNG.")
    return buf.tobytes()


def _png_from_heatmap_only(cam_slice: np.ndarray) -> bytes:
    hm = np.clip(cam_slice * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    ok, buf = cv2.imencode(".png", color)
    if not ok:
        raise InferenceError("Failed to encode heatmap PNG.")
    return buf.tobytes()


# --------------------- singleton
_pipeline_singleton: InferencePipeline | None = None
_singleton_lock = threading.Lock()


def get_pipeline() -> InferencePipeline:
    """Get (or build) the process-wide pipeline."""
    global _pipeline_singleton
    if _pipeline_singleton is not None:
        return _pipeline_singleton
    with _singleton_lock:
        if _pipeline_singleton is None:
            settings = get_settings()
            cfg = settings.load_infer_cfg()
            ck_path = settings.abs_path(cfg.get("checkpoint", "data/checkpoints/best.pt"))
            _pipeline_singleton = InferencePipeline(infer_cfg=cfg, checkpoint_path=ck_path)
    return _pipeline_singleton


def reset_pipeline() -> None:
    """Force a reload on the next ``get_pipeline()`` call (e.g. after retraining)."""
    global _pipeline_singleton
    with _singleton_lock:
        if _pipeline_singleton is not None and _pipeline_singleton._gradcam is not None:
            _pipeline_singleton._gradcam.close()
        _pipeline_singleton = None
