"""Prometheus scrape endpoint. Public, like ``/health``; keep it on a private network."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import Response

from app.core.metrics import CONTENT_TYPE_LATEST, render_metrics

router = APIRouter(tags=["meta"])


@router.get("/metrics", summary="Prometheus metrics")
async def metrics() -> Response:
    return Response(content=render_metrics(), media_type=CONTENT_TYPE_LATEST)
