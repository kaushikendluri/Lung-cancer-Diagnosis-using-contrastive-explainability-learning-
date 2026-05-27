"""Model architecture tests."""
import torch


def test_lungnet_forward_shapes():
    from app.ml.models import build_model

    model = build_model({"num_classes": 3, "attention_heads": 2})
    model.eval()
    x = torch.randn(2, 1, 16, 32, 32)
    out = model(x)
    assert out["logits"].shape == (2, 3)
    assert out["projection"].ndim == 2 and out["projection"].size(0) == 2
    assert out["feature_map"].size(0) == 2


def test_gradcam_shape_and_range():
    from app.ml.explainability.gradcam3d import GradCAM3D
    from app.ml.models import build_model

    model = build_model({"attention_heads": 2})
    cam = GradCAM3D(model)
    try:
        x = torch.randn(1, 1, 16, 32, 32)
        m, cls = cam.generate(x)
        assert m.shape == (1, 16, 32, 32)
        assert 0.0 <= float(m.min()) <= float(m.max()) <= 1.0 + 1e-4
        assert isinstance(cls, int)
    finally:
        cam.close()


def test_combined_loss_runs_backward():
    from app.ml.explainability.losses import CombinedLoss
    from app.ml.explainability.gradcam3d import GradCAM3D
    from app.ml.models import build_model

    model = build_model({"attention_heads": 2})
    crit = CombinedLoss(w_ce=1.0, w_nt=0.3, w_ssc=0.1)
    cam = GradCAM3D(model)
    try:
        x1 = torch.randn(2, 1, 16, 32, 32, requires_grad=False)
        x2 = torch.randn(2, 1, 16, 32, 32, requires_grad=False)
        y = torch.tensor([0, 2])
        o1 = model(x1)
        o2 = model(x2)
        loss = crit(
            logits=o1["logits"], labels=y,
            z1=o1["projection"], z2=o2["projection"],
            gradcam=cam, x1=x1, x2=x2,
        )
        assert loss.total.requires_grad
        loss.total.backward()
    finally:
        cam.close()


def test_dice_iou_metrics():
    import numpy as np
    from app.ml.explainability.metrics import dice_score, iou_score

    cam = np.zeros((4, 8, 8), dtype=np.float32)
    cam[:, 2:6, 2:6] = 1.0
    mask = np.zeros_like(cam)
    mask[:, 2:6, 2:6] = 1.0
    assert dice_score(cam, mask) > 0.99
    assert iou_score(cam, mask) > 0.99
