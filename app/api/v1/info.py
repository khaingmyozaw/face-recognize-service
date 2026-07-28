"""Service/model info endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app import __version__
from app.api.deps import get_engine, require_api_key
from app.config import Settings, get_settings
from app.services.face_engine import FaceEngine

router = APIRouter(tags=["meta"], dependencies=[Depends(require_api_key)])


@router.get("/info", summary="Model + service configuration")
async def info(
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> dict:
    engine_info = engine.info
    return {
        "service_version": __version__,
        "model_name": engine_info.model_name if engine_info else None,
        "embedding_dim": engine_info.embedding_dim if engine_info else None,
        "det_size": list(engine_info.det_size) if engine_info else None,
        "providers": engine_info.providers if engine_info else [],
        "match_threshold": settings.match_threshold,
        "min_face_confidence": settings.min_face_confidence,
        "max_image_mb": settings.max_image_mb,
        "max_identify_candidates": settings.max_identify_candidates,
        "video": {
            "max_video_mb": settings.max_video_mb,
            "sample_fps": settings.video_sample_fps,
            "max_frames": settings.video_max_frames,
            "min_frames_with_face": settings.video_min_frames_with_face,
        },
    }
