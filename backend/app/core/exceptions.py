"""Domain exceptions and FastAPI handlers."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.logging import logger


class LungAIError(Exception):
    """Base class for LungAI domain errors."""

    status_code: int = 400

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class InvalidUploadError(LungAIError):
    status_code = 400


class UnsupportedFormatError(LungAIError):
    status_code = 415


class ModelNotReadyError(LungAIError):
    status_code = 503


class InferenceError(LungAIError):
    status_code = 500


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(LungAIError)
    async def _lungai_error_handler(request: Request, exc: LungAIError) -> JSONResponse:
        logger.warning("Domain error {} on {}: {}", exc.__class__.__name__, request.url.path, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.__class__.__name__, "message": exc.message},
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on {}: {}", request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={"error": "InternalServerError", "message": "An unexpected error occurred."},
        )
