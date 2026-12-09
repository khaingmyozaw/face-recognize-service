"""Service/model info endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app import __version__
from app.api.deps import get_engine, require_api_key, set_audit
from app.config import Settings, get_settings
from app.services.face_engine import FaceEngine
from app.services.model_identity import identity_of

router = APIRouter(tags=["meta"], dependencies=[Depends(require_api_key)])


@router.get("/info", summary="Model + service configuration")
async def info(
    request: Request,
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> dict:
    engine_info = engine.info
    model_id, _model_version = identity_of(engine)
    set_audit(request, decision="info", score=None, model_id=model_id)
    thresholds = settings.quality_thresholds()
    return {
        "service_version": __version__,
        "model_name": engine_info.model_name if engine_info else None,
        "model_id": engine_info.model_id if engine_info else None,
        "model_version": engine_info.model_version if engine_info else None,
        "modules": list(engine_info.modules) if engine_info else [],
        "embedding_dim": engine_info.embedding_dim if engine_info else None,
        "det_size": list(engine_info.det_size) if engine_info else None,
        "providers": engine_info.providers if engine_info else [],
        "match_threshold": settings.match_threshold,
        "min_face_confidence": settings.min_face_confidence,
        "max_image_mb": settings.max_image_mb,
        "max_identify_candidates": settings.max_identify_candidates,
        "liveness_mode": settings.liveness_mode,
        "liveness_checker": settings.liveness_checker,
        "quality": {
            "enabled": thresholds.enabled,
            "min_faces": thresholds.min_faces,
            "max_faces": thresholds.max_faces,
            "min_face_px": thresholds.min_face_px,
            "min_det_score": thresholds.min_det_score,
            "min_blur": thresholds.min_blur,
            "min_brightness": thresholds.min_brightness,
            "max_brightness": thresholds.max_brightness,
            "max_roll_deg": thresholds.max_roll_deg,
            "max_yaw": thresholds.max_yaw,
            "max_pitch": thresholds.max_pitch,
        },
        "rate_limit": {
            "per_key": settings.rate_limit_per_key,
            "window_seconds": settings.rate_limit_window_seconds,
            "verify_subject_limit": settings.verify_subject_limit,
            "verify_subject_window_seconds": settings.verify_subject_window_seconds,
        },
        "video": {
            "max_video_mb": settings.max_video_mb,
            "sample_fps": settings.video_sample_fps,
            "max_frames": settings.video_max_frames,
            "min_frames_with_face": settings.video_min_frames_with_face,
        },
    }
