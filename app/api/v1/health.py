"""Public health and readiness endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app import __version__

router = APIRouter(tags=["meta"])


@router.get("/health", summary="Liveness / readiness probe")
async def health(request: Request) -> dict:
    engine = getattr(request.app.state, "engine", None)
    ready = engine is not None and getattr(engine, "info", None) is not None
    info = engine.info if ready else None
    return {
        "status": "ok" if ready else "starting",
        "version": __version__,
        "engine_ready": ready,
        "model": info.model_name if info else None,
        "model_id": info.model_id if info else None,
        "model_version": info.model_version if info else None,
        "embedding_dim": info.embedding_dim if info else None,
    }
