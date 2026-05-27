#!/usr/bin/env bash
# Generate one sample synthetic case you can upload via the UI.
# Usage:  ./scripts/sample_case.sh [normal|benign|malignant]
set -euo pipefail
cd "$(dirname "$0")/.."

LABEL="${1:-malignant}"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r backend/requirements.txt > /dev/null

PYTHONPATH=backend python - <<PY
from pathlib import Path
import numpy as np, SimpleITK as sitk
from app.ml.preprocessing import synthesize
out = Path("data/raw") / f"sample_{'${LABEL}'}"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng()
vol, mask = synthesize.synthesize_case('${LABEL}', (32, 96, 96), rng)
sitk.WriteImage(sitk.GetImageFromArray(vol.astype('float32')), str(out / 'volume.nii.gz'))
sitk.WriteImage(sitk.GetImageFromArray(mask.astype('float32')), str(out / 'mask.nii.gz'))
print(f"Created {out/'volume.nii.gz'}")
print("Upload that file at http://localhost:5173 (or POST it to /predict).")
PY
