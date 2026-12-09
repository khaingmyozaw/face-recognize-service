"""Aggregate router for the /v1 namespace."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import compare, detect, embed, health, identify, info, metrics, verify, video

api_v1_router = APIRouter()

# Public
api_v1_router.include_router(health.router, prefix="")
api_v1_router.include_router(metrics.router, prefix="")

# Authenticated
api_v1_router.include_router(info.router, prefix="/v1")
api_v1_router.include_router(detect.router, prefix="/v1")
api_v1_router.include_router(embed.router, prefix="/v1")
api_v1_router.include_router(compare.router, prefix="/v1")
api_v1_router.include_router(verify.router, prefix="/v1")
api_v1_router.include_router(identify.router, prefix="/v1")
api_v1_router.include_router(video.router, prefix="/v1")
