"""Shared pytest fixtures."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture(scope="session")
def synth_volume() -> np.ndarray:
    """A small (D, H, W) synthetic CT volume in HU."""
    from app.ml.preprocessing.synthesize import synthesize_case

    rng = np.random.default_rng(0)
    vol, _ = synthesize_case("benign", (32, 64, 64), rng)
    return vol


@pytest.fixture(scope="session")
def synth_volume_with_mask():
    from app.ml.preprocessing.synthesize import synthesize_case

    rng = np.random.default_rng(1)
    return synthesize_case("malignant", (32, 64, 64), rng)
