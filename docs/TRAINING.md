# Training Guide

## TL;DR

```bash
cd backend
pip install -r requirements.txt

# CPU smoke test — ~3 minutes, generates 24 synthetic cases:
python -m app.ml.training.train --config ../configs/train.yaml --quick

# Full training on real data — see "LIDC-IDRI" section below:
python -m app.ml.training.train --config ../configs/train.yaml
```

Outputs land in `data/checkpoints/`:

* `best.pt` — best validation macro-F1
* `last.pt` — most recent
* `test_report.json` — final metrics (accuracy, macro precision/recall/F1, ROC-AUC,
   confusion matrix, average Dice and IoU vs. ground-truth masks)
* `history.json` — per-epoch training/val loss + accuracy/F1
* `tb/` — TensorBoard event files

## Configuration

`configs/train.yaml` is the single source of truth. The most-tweaked knobs:

```yaml
data:
  raw_dir: data/raw                 # where labels.csv and case_*/ live
  image_size: [96, 96, 64]          # D H W after resize
  hu_window: [-1000, 400]           # lung HU window
  num_classes: 3
  class_names: ["normal", "benign", "malignant"]

model:
  attention_heads: 4
  feature_dim: 512
  projection_dim: 128
  dropout: 0.3

optim:
  optimizer: adamw
  lr: 3.0e-4
  batch_size: 4
  max_epochs: 50
  amp: true                         # mixed precision (CUDA only)
  scheduler: onecycle

loss:
  w_ce: 1.0                         # cross-entropy weight
  w_nt: 0.3                         # SimCLR NT-Xent weight
  w_ssc: 0.2                        # ★ Structural Saliency Consistency weight
  ntxent_temperature: 0.5
```

## Dataset format

Whatever upstream source you use, the training loop expects the same on-disk
layout produced by `app.ml.preprocessing.synthesize`:

```
data/raw/
├── labels.csv                      # columns: case_id, label
├── case_0000_normal/
│   ├── volume.nii.gz               # 3D volume (HU recommended)
│   └── mask.nii.gz                 # binary nodule mask (optional, all-zeros for normals)
├── case_0001_normal/
│   ...
└── case_0NNN_malignant/
    └── ...
```

`mask.nii.gz` is optional but recommended — without it the Dice/IoU metrics in
the final evaluation will be unavailable.

## Preparing LIDC-IDRI

The Lung Image Database Consortium dataset is the standard public benchmark.
Once you've downloaded the DICOM tarballs and the XML annotation files, the
following pseudocode walks each case and emits the format above:

```python
import pylidc as pl                          # pip install pylidc
import SimpleITK as sitk
from pathlib import Path

OUT = Path("data/raw"); OUT.mkdir(parents=True, exist_ok=True)
rows = ["case_id,label"]

for scan in pl.query(pl.Scan).all():
    nods = scan.cluster_annotations()
    vol  = scan.to_volume()                  # HU, (D, H, W)

    if not nods:
        label = "normal"
        mask = (vol * 0).astype("uint8")
    else:
        # report-grade malignancy mode of the cluster
        mal = max(int(round(sum(a.malignancy for a in cluster) / len(cluster)))
                  for cluster in nods)
        label = "malignant" if mal >= 4 else "benign"
        mask = scan.to_volume(annotations=nods).astype("uint8")

    cid = f"case_{scan.id:04d}_{label}"
    d = OUT / cid; d.mkdir(exist_ok=True)
    sitk.WriteImage(sitk.GetImageFromArray(vol.astype("float32")), d / "volume.nii.gz")
    sitk.WriteImage(sitk.GetImageFromArray(mask),                  d / "mask.nii.gz")
    rows.append(f"{cid},{label}")

(OUT / "labels.csv").write_text("\n".join(rows))
```

(Malignancy thresholding is conventional: LIDC scores 1–5, where 4–5 are
"moderately/highly suspicious".)

## What happens in each epoch

```
for x1, x2, y, mask in train_loader:
    out1 = model(x1)
    out2 = model(x2)

    loss = w_ce  · CrossEntropy(out1.logits, y)
         + w_nt  · NT_Xent(out1.projection, out2.projection)
         + w_ssc · SaliencyConsistency(gradcam(x1), gradcam(x2))   # ★

    loss.backward()         # under autocast/grad-scaler when on CUDA
    optimizer.step()
    scheduler.step()        # OneCycleLR
```

Then a no-augmentation validation pass produces macro-F1 → early stopping +
best-checkpoint persistence are driven from that.

## Tips & gotchas

* **GPU memory.** Default config (`image_size=[96,96,64]`, `batch=4`) needs ~6 GB.
  Drop batch to 2 or shape to `[64,64,48]` if you're on an 8 GB card.
* **The SSC term is the expensive one.** It needs an extra differentiable Grad-CAM
  pass per view. To warm up cheaper, set `w_ssc=0` for the first few epochs and
  rerun training with `w_ssc=0.2` from the last checkpoint.
* **TensorBoard.** `tensorboard --logdir data/checkpoints/tb` shows per-step
  total loss, each loss component, LR, and per-epoch val accuracy/F1.
* **Class imbalance.** Synthetic data is balanced; LIDC is heavily skewed toward
  benign/normal. Consider a `WeightedRandomSampler` or per-class CE weights.
* **Reproducibility.** Pass `--device cpu` for deterministic-ish CPU runs; set
  `torch.manual_seed` at the top of `train.py` if you need bit-exactness.
