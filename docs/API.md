# API Reference

LungAI exposes a small REST surface. Full interactive docs are auto-generated at
[`/docs`](http://localhost:8000/docs) (Swagger UI) and
[`/redoc`](http://localhost:8000/redoc) (ReDoc) when the server is running.

Default base URL in development: `http://localhost:8000`.

---

## `GET /health`

Lightweight liveness probe + model-readiness check.

**Response 200**

```json
{
  "status": "ok",
  "version": "1.0.0",
  "model_loaded": true,
  "device": "cpu",
  "classes": ["normal", "benign", "malignant"]
}
```

`model_loaded` is `false` if no checkpoint is found at the configured path. The
server still responds (so monitoring works), but `POST /predict` will return 503.

---

## `GET /model/info`

Architecture metadata for the loaded checkpoint.

**Response 200**

```json
{
  "architecture": "LungNet (3D ResNet-18 + Global Context Attention + SimCLR head)",
  "num_parameters": 9157411,
  "feature_dim": 256,
  "input_shape": [1, 48, 48, 32],
  "classes": ["normal", "benign", "malignant"],
  "checkpoint_path": "/.../data/checkpoints/best.pt",
  "checkpoint_epoch": null
}
```

**Errors**: `503` if the model isn't loaded.

---

## `POST /predict`

Upload a thoracic CT scan and receive the diagnosis + Grad-CAM visualizations.

**Request** — `multipart/form-data` with a single field `file`.

| Format | Extension(s) | Notes |
|---|---|---|
| NIfTI | `.nii`, `.nii.gz` | Preferred. Volume-native; HU-aware. |
| DICOM series | `.zip` containing `*.dcm` | All slices of one study. |
| Single DICOM | `.dcm` | Treated as a 1-slice series. |
| Image stack | `.zip` of `.png/.jpg/.tif` | Slices sorted alphabetically. |
| 2D fallback | `.png`, `.jpg`, `.tif`, `.bmp` | Promoted to a thin volume. |

Max upload size: `LUNGAI_MAX_UPLOAD_MB` (default **200 MB**).

**Example**

```bash
curl -F "file=@scan.nii.gz" http://localhost:8000/predict
```

**Response 200** (truncated)

```json
{
  "case_id": "0a4f...e5",
  "predicted_class": "malignant",
  "predicted_index": 2,
  "confidence": 0.8413,
  "probabilities": {
    "normal": 0.0421,
    "benign": 0.1166,
    "malignant": 0.8413
  },
  "inference_ms": 873.0,
  "num_slices": 32,
  "target_slice_index": 14,
  "explainability": {
    "method": "Grad-CAM-3D",
    "target_layer": "encoder.layer4",
    "consistency_learning": "Structural Saliency Consistency (contrastive)"
  },
  "metrics": {},
  "artifact_id": "24947c5960c3",
  "images": {
    "triptych":         "http://localhost:8000/artifacts/24947c5960c3/image/triptych",
    "montage":          "http://localhost:8000/artifacts/24947c5960c3/image/montage",
    "original_central": "http://localhost:8000/artifacts/24947c5960c3/image/original_central",
    "cam_central":      "http://localhost:8000/artifacts/24947c5960c3/image/cam_central",
    "heatmap_central":  "http://localhost:8000/artifacts/24947c5960c3/image/heatmap_central"
  }
}
```

`target_slice_index` is the axial slice with the highest cumulative Grad-CAM
intensity — i.e. the one the model most attended to. The frontend uses it as the
default preview.

**Errors**

| Code | Reason |
|---|---|
| 400  | Empty file, unreadable DICOM, no slices in zip, bad NIfTI header. |
| 413  | File larger than `LUNGAI_MAX_UPLOAD_MB`. |
| 415  | Unsupported extension. |
| 503  | No checkpoint loaded — run training first. |
| 500  | Internal inference error (rare). |

---

## `GET /artifacts/{artifact_id}/image/{name}`

Fetch a PNG visualization produced by a previous prediction.

`name` is one of: `triptych`, `montage`, `original_central`, `cam_central`,
`heatmap_central`.

**Response** — `image/png` (binary)

```bash
curl -o overlay.png \
  http://localhost:8000/artifacts/24947c5960c3/image/cam_central
```

**Errors**: `404` if the artifact or image name doesn't exist.

---

## `GET /artifacts/{artifact_id}/report`

Download the PDF clinical report for a prediction.

**Response** — `application/pdf` (attachment with filename
`lungai_report_{artifact_id}.pdf`).

The 2-page report contains:

* Case summary table (predicted class, confidence, timing).
* Class probability breakdown.
* Explanation-quality metrics (Dice/IoU vs. ground-truth mask, if available).
* Grad-CAM triptych.
* Axial slice montage.

**Errors**: `404` if no report was generated for that artifact.

---

## CORS

By default, CORS is wide open for development (`LUNGAI_CORS_ORIGINS='["*"]'`).
For production, set an explicit allowlist:

```bash
export LUNGAI_CORS_ORIGINS='["https://lungai.example.com"]'
```

## Environment variables

All settings are env-overridable (prefix `LUNGAI_`). See `app/core/config.py`.

| Variable | Default |
|---|---|
| `LUNGAI_DEBUG`             | `false` |
| `LUNGAI_UPLOAD_DIR`        | `data/uploads` |
| `LUNGAI_OUTPUT_DIR`        | `data/outputs` |
| `LUNGAI_REPORT_DIR`        | `data/reports` |
| `LUNGAI_CHECKPOINT_DIR`    | `data/checkpoints` |
| `LUNGAI_INFER_CONFIG_PATH` | `configs/infer.yaml` |
| `LUNGAI_TRAIN_CONFIG_PATH` | `configs/train.yaml` |
| `LUNGAI_MAX_UPLOAD_MB`     | `200` |
| `LUNGAI_CORS_ORIGINS`      | `["*"]` |
