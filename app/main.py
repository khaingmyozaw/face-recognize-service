"""FastAPI application factory and lifespan management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.errors import register_exception_handlers
from app.api.middleware import RequestContextMiddleware
from app.api.v1.router import api_v1_router
from app.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.core.rate_limit import SlidingWindowRateLimiter
from app.services.face_engine import FaceEngine

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the face engine once at startup, release on shutdown."""
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Starting Face Recognition Service v%s", __version__)
    app.state.rate_limiter = SlidingWindowRateLimiter()
    app.state.liveness_checker_override = None

    engine = FaceEngine(
        model_name=settings.model_name,
        model_root=settings.model_root,
        det_size=settings.det_size_tuple(),
        providers=settings.providers_list(),
        ctx_id=settings.ctx_id,
        allowed_modules=settings.modules_list(),
        intra_op_threads=settings.ort_intra_op_threads,
        model_id=settings.model_id,
        model_version=settings.model_version,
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
            "Stateless face detection, embedding, and 1:1 verification microservice. "
            "Callers store embeddings. This process does not."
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
    # Added last so it is the outermost middleware and can time the full request.
    app.add_middleware(RequestContextMiddleware)

    register_exception_handlers(app)
    app.include_router(api_v1_router)

    return app


app = create_app()
