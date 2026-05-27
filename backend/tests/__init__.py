"""Smoke tests for LungAI."""
from __future__ import annotations

import sys
from pathlib import Path

# Add backend to sys.path so tests run from project root or backend/
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
