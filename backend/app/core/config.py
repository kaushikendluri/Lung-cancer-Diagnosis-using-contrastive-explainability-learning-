"""Centralized configuration via Pydantic Settings + YAML."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Resolve project root: backend/app/core/config.py -> backend/app/core -> backend/app -> backend -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Runtime settings.

    Reads from environment variables (prefix LUNGAI_), with optional .env file.
    Path defaults are resolved relative to the project root.
    """

    model_config = SettingsConfigDict(
        env_prefix="LUNGAI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General
    app_name: str = "LungAI"
    debug: bool = False

    # Storage paths (relative to PROJECT_ROOT unless absolute)
    upload_dir: str = "data/uploads"
    output_dir: str = "data/outputs"
    report_dir: str = "data/reports"
    checkpoint_dir: str = "data/checkpoints"

    # Inference config
    infer_config_path: str = "configs/infer.yaml"
    train_config_path: str = "configs/train.yaml"

    # API
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    max_upload_mb: int = 200

    # ----- helpers -----
    def abs_path(self, p: str | Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    def load_infer_cfg(self) -> dict[str, Any]:
        path = self.abs_path(self.infer_config_path)
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def load_train_cfg(self) -> dict[str, Any]:
        path = self.abs_path(self.train_config_path)
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def ensure_dirs(self) -> None:
        for sub in (self.upload_dir, self.output_dir, self.report_dir, self.checkpoint_dir):
            self.abs_path(sub).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
