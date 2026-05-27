"""End-to-end API smoke tests."""
from pathlib import Path
import pytest


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.main import app

    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert "classes" in j


def test_predict_with_synthetic_volume(client, tmp_path):
    """Skip if no checkpoint exists (CI without training step)."""
    import SimpleITK as sitk
    from app.ml.preprocessing.synthesize import synthesize_case
    import numpy as np

    # Need a checkpoint for inference; train.py creates one in data/checkpoints/best.pt
    from app.core.config import get_settings
    settings = get_settings()
    ck = settings.abs_path("data/checkpoints/best.pt")
    if not ck.exists():
        pytest.skip("No checkpoint available — run `python -m app.ml.training.train --quick` first.")

    rng = np.random.default_rng(7)
    vol, _ = synthesize_case("malignant", (24, 48, 48), rng)
    p = tmp_path / "case.nii.gz"
    sitk.WriteImage(sitk.GetImageFromArray(vol.astype("float32")), str(p))

    with open(p, "rb") as f:
        r = client.post("/predict", files={"file": ("case.nii.gz", f, "application/gzip")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["predicted_class"] in {"normal", "benign", "malignant"}
    assert 0.0 <= j["confidence"] <= 1.0
    assert "artifact_id" in j

    art = j["artifact_id"]
    # Fetch images
    for name in ("triptych", "montage", "cam_central"):
        r2 = client.get(f"/artifacts/{art}/image/{name}")
        assert r2.status_code == 200
        assert r2.headers["content-type"] == "image/png"
    # Fetch report
    r3 = client.get(f"/artifacts/{art}/report")
    assert r3.status_code == 200
    assert r3.headers["content-type"] == "application/pdf"
    assert len(r3.content) > 1000
