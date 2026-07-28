"""FastAPI application factory and lifespan management."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.errors import register_exception_handlers
from app.api.v1.router import api_v1_router
from app.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.services.face_engine import FaceEngine

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the InsightFace engine once at startup, release on shutdown."""
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Starting Face Recognition Service v%s", __version__)

    engine = FaceEngine(
        model_name=settings.model_name,
        model_root=settings.model_root,
        det_size=settings.det_size_tuple(),
        providers=settings.providers_list(),
        ctx_id=settings.ctx_id,
    )
    engine.load()
    app.state.engine = engine
    app.state.settings = settings

    try:
        yield
    finally:
        logger.info("Shutting down Face Recognition Service")
        app.state.engine = None


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = settings or get_settings()

    app = FastAPI(
        title="Face Recognition Service",
        version=__version__,
        description=(
            "Stateless face detection, embedding, and comparison microservice "
            "powered by InsightFace + ONNX Runtime."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(api_v1_router)

    return app


app = create_app()
