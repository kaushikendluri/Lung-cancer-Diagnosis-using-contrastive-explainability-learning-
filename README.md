# LungAI — Lung Cancer Diagnosis using Contrastive Explainability Learning

End-to-end, production-quality AI healthcare platform that classifies thoracic CT scans into
**Normal / Benign / Malignant** with consistent, contrastive-trained visual explanations.

The system is a faithful, upgraded implementation of the research project
*"Lung Cancer Diagnosis Using Contrastive Explainability Learning"* by Endluri, Neemia and Singh
(SRM Institute of Science and Technology, 2026), redesigned as a real, deployable platform.

---

## What this project actually is

A complete, working stack — not a demo. Every layer is functional:

| Layer | Stack | What it does |
|---|---|---|
| **Frontend** | React 18 + Vite + TailwindCSS | Drag-drop DICOM/NIfTI/PNG upload, live inference dashboard, Grad-CAM overlay, segmentation preview, analytics, PDF report download |
| **Backend API** | FastAPI + Pydantic + Uvicorn | Async REST endpoints for preprocessing, inference, explainability, reports, model registry |
| **ML core** | PyTorch 2.x | 3D hybrid CNN + transformer attention, contrastive SimCLR pretraining, supervised fine-tune, Grad-CAM, saliency, attention rollout |
| **Preprocessing** | pydicom, SimpleITK, scikit-image | DICOM loading, HU normalization, lung segmentation, isotropic resampling, augmentation |
| **Reporting** | ReportLab | Downloadable per-case PDF clinical reports |
| **Training** | AMP, OneCycle LR, TensorBoard | Mixed-precision, early stopping, checkpointing, full eval metrics |

---

## Research methodology implemented

Per the project report (Section 4.3), four modules form the backbone:

1. **Volumetric Feature Encoding Module** — 3D ResNet-style backbone with residual blocks extracts multi-scale volumetric features from CT volumes.
2. **Global Context Attention Module** — Lightweight transformer block applies self-attention over flattened spatial tokens for long-range context (replaces and extends Grad-CAM-only attention).
3. **Structural Saliency Consistency Learning (SSCL) Module** — *Novel contribution.* SimCLR-style NT-Xent contrastive loss is augmented with a saliency-consistency term that forces Grad-CAM maps of two augmentations of the same scan to agree (cosine similarity on attention maps), producing stable, class-discriminative explanations.
4. **Classification Module** — Multi-layer head producing logits over {normal, benign, malignant} with calibrated softmax confidence.

Loss = `λ_ce · CrossEntropy  +  λ_nt · NT-Xent  +  λ_ssc · SaliencyConsistency`

Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, plus **Dice / IoU between Grad-CAM and ground-truth nodule masks** (the explainability-quality metrics from the original paper).

---

## Quick start

### Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Generate synthetic CT data so the app runs without LIDC-IDRI:
python -m app.ml.preprocessing.synthesize --num 60 --out ../data/raw

# Build a baseline checkpoint (CPU-friendly: ~3 min):
python -m app.ml.training.train --config ../configs/train.yaml --quick

# Run API:
uvicorn app.main:app --reload --port 8000
```

Swagger UI: <http://localhost:8000/docs>

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>.

### Docker (one-shot)

```bash
docker compose up --build
```

---

## Repository layout

```
lungai/
├── backend/
│   ├── app/
│   │   ├── main.py                 FastAPI entrypoint
│   │   ├── api/                    REST routers (upload, predict, explain, report, health)
│   │   ├── core/                   Config, logging, exceptions
│   │   ├── schemas/                Pydantic request/response models
│   │   ├── services/               Business logic (inference, report)
│   │   ├── ml/
│   │   │   ├── models/             3D hybrid CNN + attention + SimCLR head
│   │   │   ├── preprocessing/      DICOM, HU, segmentation, augmentation, synth data
│   │   │   ├── explainability/     Grad-CAM, saliency, contrastive saliency loss
│   │   │   ├── training/           train, eval, losses, callbacks
│   │   │   └── inference/          end-to-end pipeline
│   │   └── utils/                  io, image, visualization helpers
│   ├── tests/                      pytest suite
│   └── requirements.txt
├── frontend/
│   ├── src/                        React app
│   └── package.json
├── configs/                        YAML configs (train, infer)
├── data/                           raw, processed, uploads, outputs, checkpoints, reports
├── scripts/                        one-line helpers
├── docs/                           extended docs (API, architecture, training, deploy)
├── docker-compose.yml
└── README.md
```

---

## Documentation

- `docs/ARCHITECTURE.md` — system + model architecture, module-by-module
- `docs/API.md` — REST endpoint reference with examples
- `docs/TRAINING.md` — dataset prep (LIDC-IDRI), training, hyperparameters
- `docs/EXPLAINABILITY.md` — contrastive saliency consistency, Grad-CAM, Dice/IoU
- `docs/DEPLOYMENT.md` — Docker, gunicorn, NGINX, GPU, env vars

---

## License & disclaimer

For research and educational use. **Not a medical device.** Predictions must not be used for
clinical diagnosis without licensed-physician oversight.
