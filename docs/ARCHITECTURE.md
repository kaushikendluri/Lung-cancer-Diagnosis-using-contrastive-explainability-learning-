# Architecture

This document describes the LungAI system at three levels: the request lifecycle,
the model architecture, and the contrastive-explainability learning recipe.

## 1. System architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                                    Browser                                   │
│   React + Vite + Tailwind UI  (Header · Dropzone · ResultPanel · Charts)     │
└─────────────────────────────────────┬────────────────────────────────────────┘
                                      │  HTTPS / multipart
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                                FastAPI server                                │
│ ┌────────────────────────┐  ┌──────────────────────┐  ┌────────────────────┐ │
│ │ Routers                │  │ Services             │  │ Core               │ │
│ │  · /health             │  │  · build_clinical_   │  │  · settings (env)  │ │
│ │  · /model/info         │  │     report (PDF)     │  │  · logging         │ │
│ │  · /predict            │  │                      │  │  · exceptions      │ │
│ │  · /artifacts/*        │  │                      │  │                    │ │
│ └─────────────┬──────────┘  └──────────────────────┘  └────────────────────┘ │
│               │                                                              │
│               ▼                                                              │
│ ┌──────────────────────────────────────────────────────────────────────────┐ │
│ │  ml.inference.InferencePipeline  (process-wide singleton, lazy-loaded)   │ │
│ │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌─────────┐ │ │
│ │  │ Loader       │ →  │ Preprocess   │ →  │ LungNet      │ →  │ GradCAM │ │ │
│ │  │ DICOM/NIfTI/ │    │ HU window +  │    │ 3D CNN +     │    │ + viz   │ │ │
│ │  │ PNG/zip      │    │ lung mask +  │    │ attention +  │    │ + PDF   │ │ │
│ │  │              │    │ resize       │    │ classifier   │    │         │ │ │
│ │  └──────────────┘    └──────────────┘    └──────────────┘    └─────────┘ │ │
│ └──────────────────────────────────────────────────────────────────────────┘ │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                │
                                ▼
                      ┌─────────────────────┐
                      │ Filesystem          │
                      │  data/uploads/{id}/ │
                      │  data/outputs/{id}/ │
                      │     images/*.png    │
                      │     report/         │
                      │       report.pdf    │
                      │  data/checkpoints/  │
                      │     best.pt         │
                      └─────────────────────┘
```

### Request lifecycle (POST /predict)

1. **Upload**  — `app/utils/storage.stage_upload()` writes the bytes under a new
   `artifact_id`, transparently unzipping zip uploads.
2. **Load**  — `app/ml/preprocessing/loader.load_volume()` auto-detects the format
   (DICOM series, NIfTI, image stack, single PNG/JPG) and returns a `Volume`
   dataclass that carries `(D,H,W)` array, voxel spacing, and an `is_hu` flag.
3. **Preprocess**  — `preprocess_volume()` HU-clamps to `[-1000, 400]`, optionally
   runs the 2D-per-slice lung segmentation, applies the mask, and isotropically
   resizes to the model's training input shape.
4. **Forward pass**  — `LungNet(x)` returns logits, projection, refined feature
   map, and attention weights.
5. **Explanation**  — `GradCAM3D.generate()` hooks `encoder.layer4`, captures
   activations and gradients of the predicted class, computes channel-weighted
   activation sums and trilinearly upsamples to input resolution.
6. **Visualization**  — central-slice triptych + axial montage, plus three
   single-image PNGs (original, heatmap, overlay).
7. **Report**  — `services.report.build_clinical_report()` renders a 2-page PDF
   with class probabilities, explainability metadata, and the visualizations.
8. **Persistence**  — PNGs and PDF land under `data/outputs/{artifact_id}/`. The
   API response contains URLs the frontend uses to fetch them.

## 2. Model architecture — LungNet

The four research modules described in §4.3 of the project report are realized as
four PyTorch modules composed in series.

```
                  Input volume (B, 1, D, H, W)
                            │
            ┌───────────────▼───────────────┐
            │  ResNet3D — 3D residual stem  │  Module 1: Volumetric Feature Encoding
            │   conv7×7→bn→relu→maxpool      │
            │   layer1 (32→32, 2 blocks)    │
            │   layer2 (32→64, 2 blocks, /2)│
            │   layer3 (64→128, 2 blocks,/2)│
            │   layer4 (128→256, 2 blocks,/2)│  ← Grad-CAM hook here
            └───────────────┬───────────────┘
                            │ c4: (B, 256, D', H', W')
                            ▼
            ┌──────────────────────────────────┐
            │  GlobalContextAttention          │  Module 2: Global Context Attention
            │   tokens = flatten spatial dims  │
            │   add learned 3D pos embedding   │
            │   multi-head self-attention (×4) │
            │   MLP block (gelu, ratio=2)      │
            │   reshape → (B, 256, D', H', W') │
            └───────────────┬──────────────────┘
                            │
                            ▼
                  AdaptiveAvgPool3d(1) → (B, 256)
                            │
            ┌───────────────┴────────────────┐
            ▼                                ▼
   ┌────────────────┐              ┌─────────────────┐
   │ Classification │              │ Projection head │  Module 3: SimCLR + SSCL
   │  Linear → LN → │              │  Linear → GELU →│  (contrastive learning)
   │  GELU → Drop → │              │  Linear         │
   │  Linear → 3    │              │       → 128-d   │
   └───────┬────────┘              └────────┬────────┘
           │ logits (B, 3)                  │ z (B, 128)
           ▼                                ▼
   CrossEntropy(labels)              NT-Xent(z1, z2)
                                          +
                              SaliencyConsistency(cam1, cam2)
```

**Parameter count:** ~9.2 M (at default config, `feature_dim=512`). The "narrow stem"
(starting at 32 channels rather than 64) cuts memory in half so the network fits in
a small CPU footprint for the smoke-test workflow.

### Loss

```
L_total = w_ce · CrossEntropy(logits, y)
        + w_nt · NT-Xent(z1, z2)
        + w_ssc · SaliencyConsistency(cam(x1), cam(x2))
```

The default weights are `w_ce=1.0, w_nt=0.3, w_ssc=0.2`. These multipliers can be
edited in `configs/train.yaml` without re-architecting.

## 3. Structural Saliency Consistency Learning

This is the contribution that makes the project research-novel. Most XAI work
treats Grad-CAM as a post-hoc, read-only signal — the explanation is whatever the
trained network happens to attend to, even if that signal is unstable across
augmentations. SSCL **regularizes the explanation itself during training**.

**Mechanism** (`app/ml/explainability/losses.py::SaliencyConsistencyLoss`):

1. For each training step we already have two SimCLR views `x1, x2` of the same
   scan (produced by `contrastive_pair`).
2. We pick the model's predicted class on `x1` as the "anchor" target.
3. We run differentiable Grad-CAM **twice** with `differentiable=True`
   (gradients flow through the activation tensor), once per view.
4. Both CAMs are spatially pooled to a shared low-res grid (default 8×12×12)
   and L2-normalized.
5. The loss is `1 - cos(cam1, cam2)` — minimized when the two explanations
   point at the same anatomical region.

The result is that the network is rewarded when its *reason* for the prediction
is augmentation-invariant. The downstream effect, as shown in the report, is a
visibly more stable Grad-CAM map that aligns better with ground-truth nodule
masks (higher Dice/IoU) and is less twitchy under small rotations or contrast
changes.

## 4. Data pipeline & deployment notes

* **Default deployment surface**: FastAPI + Uvicorn, served behind any reverse
  proxy (NGINX/Caddy). For GPU inference, just set `LUNGAI_INFER_DEVICE=cuda` in
  the env and the singleton picks it up.
* **Stateless except for filesystem**: each request creates an `artifact_id`
  folder. There is no DB. For multi-replica deploys, point `data/outputs` and
  `data/uploads` at a shared volume (or S3 with a small wrapper).
* **GPU acceleration**: the training loop already uses `torch.amp.autocast` +
  `GradScaler` on CUDA; the inference pipeline transparently uses CUDA when
  available.
