"""LungAI FastAPI application entrypoint."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api import artifacts, meta, predict
from app.core.config import PROJECT_ROOT, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import logger, setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(log_dir=settings.abs_path("data/checkpoints"))
    logger.info("LungAI v{} starting up", __version__)
    settings.ensure_dirs()
    # Try to warm the inference pipeline so the first request is fast.
    # We don't hard-fail startup if the checkpoint is missing.
    try:
        from app.ml.inference.pipeline import get_pipeline

        get_pipeline()
        logger.info("Inference pipeline ready.")
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Inference pipeline not ready at startup: {}. "
            "Run `python -m app.ml.training.train --quick` to create a checkpoint.",
            exc,
        )
    yield
    logger.info("LungAI shutting down.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="LungAI — Lung Cancer Diagnosis using Contrastive Explainability Learning",
        version=__version__,
        description=(
            "End-to-end AI healthcare platform for thoracic CT diagnosis. "
            "Implements a hybrid 3D CNN + transformer-attention model trained with "
            "contrastive structural saliency consistency for stable Grad-CAM "
            "explanations across augmentations."
        ),
        lifespan=lifespan,
    )
    register_exception_handlers(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(meta.router)
    app.include_router(predict.router)
    app.include_router(artifacts.router)

    # Serve the built frontend if present.
    # The dist is built with root-relative asset paths (/assets/..., /favicon.svg),
    # so we mount assets and favicon at root level, then the SPA at /app.
    frontend_dist = PROJECT_ROOT / "frontend" / "dist"
    if frontend_dist.exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
        favicon = frontend_dist / "favicon.svg"
        if favicon.exists():
            from fastapi.responses import FileResponse

            @app.get("/favicon.svg", include_in_schema=False)
            def favicon_route():
                return FileResponse(str(favicon))

        app.mount("/app", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
        logger.info("Mounted frontend at /app from {}", frontend_dist)

    @app.get("/", include_in_schema=False)
    def root():
        return {
            "name": "LungAI",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "predict": "POST /predict",
        }

    return app


app = create_app()
