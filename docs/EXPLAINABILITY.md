# Explainability

LungAI doesn't just predict — it shows *why*. This document walks through how
that "why" is computed, validated, and rendered.

## 1. The 30-second mental model

After the encoder + attention block, the last 3D convolutional feature map
`(B, 256, D', H', W')` is the model's most semantically rich representation. A
voxel that's high in many of those 256 channels is "looking at" something
discriminative. Grad-CAM weighs each channel by how much it would change the
predicted class score, then sums them — producing a single 3D heatmap aligned
with the input volume.

We then **train the model to keep that heatmap stable under augmentation** —
that's the contrastive explainability part.

## 2. Step-by-step: 3D Grad-CAM

Implementation: `app/ml/explainability/gradcam3d.py`.

1. **Forward hook** on `model.encoder.layer4` stores the activation tensor
   `A` (shape `(B, 256, D', H', W')`).
2. **Backward hook** on the same layer stores the gradient `∂score/∂A`.
3. **Channel weights** are global-average-pooled gradients:
   `w_k = mean_{d,h,w}(∂score/∂A_k)`.
4. **Heatmap** is the ReLU of the weighted sum of activations:
   `cam = ReLU(Σ_k w_k · A_k)`.
5. **Upsample** trilinearly back to `(D, H, W)`.
6. **Normalize** to `[0, 1]` per sample.

For SSCL we keep autograd alive: `differentiable=True` calls
`torch.autograd.grad(..., create_graph=True)` so the resulting CAM tensor still
has a grad chain. That's what lets the consistency loss backpropagate through
both Grad-CAM passes.

## 3. Structural Saliency Consistency Loss

Implementation: `app/ml/explainability/losses.py::SaliencyConsistencyLoss`.

```
for each step:
    x1, x2  ← two SimCLR augmentations of the same scan
    target  ← argmax of model(x1).logits

    cam1 = GradCAM(model, x1, target_class=target, differentiable=True)
    cam2 = GradCAM(model, x2, target_class=target, differentiable=True)

    cam1d = avg_pool_3d(cam1, out_size=(8,12,12)).normalize()
    cam2d = avg_pool_3d(cam2, out_size=(8,12,12)).normalize()

    L_ssc = 1 - cos(cam1d, cam2d)         # cosine distance in [0, 2]
```

Two design choices worth flagging:

* **Same target class for both views.** Otherwise we'd be asking explanations
  for different labels to align, which doesn't make sense.
* **Low-resolution pooling.** Comparing the full upsampled CAMs is wasteful and
  noisy; pooling to ~8×12×12 keeps the loss focused on *which region* the model
  attends to, not pixel-perfect alignment.

This combines with NT-Xent (which aligns the projection embeddings) so that
**representations and explanations are jointly invariant** to augmentation — a
stronger property than either loss provides alone.

## 4. Other explanation methods exposed

* **Vanilla saliency** (`saliency.vanilla_saliency`) — absolute value of
  `∂score/∂x` aggregated over channels. Faster, noisier; useful as a sanity
  check against Grad-CAM.
* **Attention weights** — the multi-head self-attention map from
  `GlobalContextAttention` is cached at `model._last_attn_weights`. Average over
  heads, reshape to spatial dims, and you get an attention rollout heatmap.

Both are available to anyone who imports the model; the API surfaces only
Grad-CAM since it's the most clinically interpretable.

## 5. Evaluating explanations

Predictions are easy to score. Explanations need to align with **what's actually
there** — the radiologist-annotated nodule masks.

`app/ml/explainability/metrics.py` provides:

* **Dice (Sørensen–Dice coefficient).** Threshold the CAM at 0.5 to get a
  binary blob, compute `2|A∩B| / (|A|+|B|)`. Range `[0, 1]`, higher is better.
* **IoU (Jaccard).** `|A∩B| / |A∪B|`. Stricter than Dice — penalizes both
  under- and over-coverage.

The training-time evaluation pipeline computes these over up to 20 cases that
*have* a non-empty nodule mask (so normals are skipped) and reports the means
in `test_report.json`:

```json
{
  "accuracy": 0.87,
  "macro_f1": 0.86,
  "roc_auc_ovr": 0.93,
  "dice_mean": 0.41,
  "iou_mean": 0.28
}
```

A Dice of 0.4 on this metric is genuinely good. Grad-CAM is intentionally
*coarse* (it lives at the last conv resolution); nodule masks are pixel-tight.
What we want is for Dice/IoU to **rise** when SSC is added compared to a
no-SSC baseline — which is the easiest ablation to run against this codebase:

```bash
# Baseline
yq -i '.loss.w_ssc = 0.0' configs/train.yaml
python -m app.ml.training.train --config configs/train.yaml

# +SSC
yq -i '.loss.w_ssc = 0.2' configs/train.yaml
python -m app.ml.training.train --config configs/train.yaml
```

Compare the two `test_report.json` files.

## 6. Rendering

`app/ml/explainability/visualize.py` builds three artifact types:

| Artifact | What it shows | API endpoint |
|---|---|---|
| `original_central.png`  | Best-attended axial slice, grayscale | `/artifacts/{id}/image/original_central` |
| `heatmap_central.png`   | Grad-CAM only, JET colormap | `/artifacts/{id}/image/heatmap_central` |
| `cam_central.png`       | Slice + heatmap overlay, alpha=0.45 | `/artifacts/{id}/image/cam_central` |
| `triptych.png`          | original \| mask \| overlay, side by side | `/artifacts/{id}/image/triptych` |
| `montage.png`           | 8 evenly-spaced axial slices with overlays | `/artifacts/{id}/image/montage` |

All five are embedded in the PDF clinical report.

## 7. Limitations and caveats

* **Grad-CAM resolution.** The CAM is upsampled from the last conv layer's
  spatial size (`D/16 × H/16 × W/16` after the default stem). It will never
  perfectly match a millimeter-level mask — that's a property of the method,
  not a bug.
* **Multi-nodule scans.** Grad-CAM produces *one* heatmap per class. If two
  nodules of different malignancy levels are present, the map will tend to
  highlight whichever one most drove the predicted class.
* **Synthetic-data caveat.** When training on the built-in synthetic phantoms,
  the model learns features of *that distribution*. Don't expect those Dice/IoU
  numbers to transfer to LIDC.
* **Not a diagnosis.** Grad-CAM tells you what the model looked at, not what is
  medically there. Always read with a radiologist in the loop.
