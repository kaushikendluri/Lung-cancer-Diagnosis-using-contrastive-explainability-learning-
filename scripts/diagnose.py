"""Command-line LungAI inference.

Usage:
    python scripts/diagnose.py path/to/scan.nii.gz
    python scripts/diagnose.py path/to/dicom_folder/

Outputs an artifact directory (PNGs + PDF) and a one-line JSON summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.inference.pipeline import get_pipeline  # noqa: E402
from app.services.report import build_clinical_report  # noqa: E402
from app.utils.storage import save_artifact_images, save_artifact_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="LungAI command-line inference.")
    parser.add_argument("input", type=Path, help="A NIfTI file or DICOM directory.")
    parser.add_argument("--case-id", type=str, default=None)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: input not found: {args.input}", file=sys.stderr)
        return 2

    settings = get_settings()
    pipe = get_pipeline()
    result, images = pipe.run(args.input, case_id=args.case_id or args.input.stem)
    save_artifact_images(result.case_id, images)
    pdf = build_clinical_report(result, images["triptych"], images.get("montage"))
    report_path = save_artifact_report(result.case_id, pdf)

    summary = {
        "case_id": result.case_id,
        "predicted_class": result.predicted_class,
        "confidence": result.confidence,
        "probabilities": result.probabilities,
        "inference_ms": result.inference_ms,
        "report": str(report_path),
        "outputs_dir": str(settings.abs_path(settings.output_dir) / result.case_id),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
