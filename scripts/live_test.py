"""Live HTTP integration test.

Boots uvicorn in a background thread, makes real HTTP requests against
it with `requests`, and verifies the full predict → image → report flow.
This is the canonical proof that the stack is wired correctly.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve()
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import requests  # noqa: E402
import uvicorn  # noqa: E402

from app.main import app  # noqa: E402


PORT = 8772


def _serve():
    cfg = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning")
    uvicorn.Server(cfg).run()


def main() -> int:
    t = threading.Thread(target=_serve, daemon=True)
    t.start()

    # Wait for /health to respond
    base = f"http://127.0.0.1:{PORT}"
    for _ in range(50):
        try:
            r = requests.get(f"{base}/health", timeout=1)
            if r.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(0.2)
    else:
        print("FAIL: server did not start", file=sys.stderr)
        return 1

    h = requests.get(f"{base}/health", timeout=5).json()
    assert h["status"] == "ok", h
    print(f"OK  /health           {h}")

    mi = requests.get(f"{base}/model/info", timeout=5).json()
    assert "architecture" in mi
    print(f"OK  /model/info       params={mi['num_parameters']:,} arch={mi['architecture']}")

    # Predict against the first malignant synthetic case we can find
    raw_dir = PROJECT_ROOT / "data" / "raw"
    case = None
    for fav in ("malignant", "benign", "normal"):
        cases = sorted(raw_dir.glob(f"case_*_{fav}/volume.nii.gz"))
        if cases:
            case = cases[0]
            break
    if case is None:
        print("FAIL: no synthetic case found in", raw_dir, file=sys.stderr)
        return 1
    print(f"... using case: {case.parent.name}")
    with open(case, "rb") as f:
        r = requests.post(
            f"{base}/predict",
            files={"file": ("volume.nii.gz", f, "application/gzip")},
            timeout=60,
        )
    assert r.status_code == 200, (r.status_code, r.text)
    j = r.json()
    assert j["predicted_class"] in {"normal", "benign", "malignant"}
    art = j["artifact_id"]
    print(f"OK  POST /predict     pred={j['predicted_class']} conf={j['confidence']:.3f} "
          f"ms={j['inference_ms']:.0f} artifact={art}")

    # Fetch all images
    for name in ("triptych", "montage", "original_central", "cam_central", "heatmap_central"):
        rr = requests.get(f"{base}/artifacts/{art}/image/{name}", timeout=10)
        assert rr.status_code == 200, name
        assert rr.headers["content-type"] == "image/png"
        assert len(rr.content) > 100, name
        print(f"OK  GET image/{name:<18} {len(rr.content):>7} B")

    # Fetch the PDF report
    rr = requests.get(f"{base}/artifacts/{art}/report", timeout=10)
    assert rr.status_code == 200
    assert rr.headers["content-type"] == "application/pdf"
    assert len(rr.content) > 1000
    print(f"OK  GET report        {len(rr.content):>7} B")

    # Frontend
    rr = requests.get(f"{base}/app/", timeout=5)
    assert rr.status_code == 200
    assert b"<div id=\"root\">" in rr.content
    print(f"OK  GET /app/         {len(rr.content)} B (built frontend served)")

    # Swagger docs
    rr = requests.get(f"{base}/docs", timeout=5)
    assert rr.status_code == 200
    print(f"OK  GET /docs         {rr.status_code} (Swagger UI)")

    print("\n--- All endpoints reachable. End-to-end stack verified. ---")
    return 0


if __name__ == "__main__":
    sys.exit(main())
