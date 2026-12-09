"""Video-based face endpoints.

- ``POST /v1/video/enroll``   — decode a video, sample frames, aggregate embeddings
                                into a single robust identity vector.
- ``POST /v1/video/identify`` — same sampling pipeline, then rank the aggregated
                                embedding against a candidate set (1:N).

The heavy lifting (video decoding, frame sampling, face inference, aggregation)
is delegated to the service layer so the endpoint stays a thin controller.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status

from app.api.deps import get_engine, request_id_of, require_any_scope, set_audit
from app.api.v1._video_input import VideoPayload, load_video_from_request
from app.config import Settings, get_settings
from app.core.api_keys import RegisteredKey
from app.exceptions import NoFacesInVideoError, QualityRejectedError
from app.schemas.common import ErrorResponse, LivenessOut, QualityOut
from app.schemas.identify import IdentifyMatch
from app.schemas.video import (
    VideoEnrollResponse,
    VideoIdentifyJsonRequest,
    VideoIdentifyResponse,
)
from app.services.face_engine import FaceEngine
from app.services.face_service import (
    FrameEmbedding,
    aggregate_embeddings,
    embed_frames,
)
from app.services.liveness import apply_liveness
from app.services.model_identity import ensure_active_model, identity_of
from app.services.pipeline import resolve_liveness_checker
from app.services.similarity_service import rank_candidates
from app.services.video_service import VideoFrames, decode_video_base64, extract_frames

router = APIRouter(tags=["video"])

_VIDEO_ERROR_RESPONSES = {
    400: {"model": ErrorResponse},
    401: {"model": ErrorResponse},
    413: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
}


def _resolved_sampling(
    settings: Settings, *, sample_fps: float | None, max_frames: int | None
) -> tuple[float, int]:
    return (
        sample_fps if sample_fps is not None else settings.video_sample_fps,
        max_frames if max_frames is not None else settings.video_max_frames,
    )


async def _sample_video(
    payload: VideoPayload, *, settings: Settings, sample_fps: float, max_frames: int
) -> VideoFrames:
    return await asyncio.to_thread(
        extract_frames,
        payload.data,
        max_bytes=settings.max_video_bytes(),
        sample_fps=sample_fps,
        max_frames=max_frames,
        suffix=payload.suffix,
    )


async def _embed_video_frames(
    engine: FaceEngine, video: VideoFrames, *, settings: Settings
) -> list[FrameEmbedding]:
    return await asyncio.to_thread(
        embed_frames,
        engine,
        video.frames,
        video.sampled_indices,
        min_confidence=settings.min_face_confidence,
        quality=settings.quality_thresholds(),
    )


def _frames_with_embedding(results: list[FrameEmbedding]) -> list[FrameEmbedding]:
    return [r for r in results if r.face is not None and r.face.embedding]


def _usable_frames(results: list[FrameEmbedding], *, minimum: int) -> list[FrameEmbedding]:
    """Return frames that produced an embedding, or explain why none did."""
    usable = _frames_with_embedding(results)
    if len(usable) >= minimum:
        return usable
    rejected = [row for row in results if row.quality is not None and not row.quality.accepted]
    if rejected:
        reasons: list[str] = []
        for row in rejected:
            if row.quality is not None:
                reasons.extend(row.quality.reasons)
        unique = list(dict.fromkeys(reasons))
        score = rejected[0].quality.det_score if rejected[0].quality is not None else None
        raise QualityRejectedError(
            "Not enough video frames passed quality checks.",
            details={
                "reasons": unique,
                "frames_sampled": len(results),
                "frames_with_face": len(usable),
                "frames_rejected": len(rejected),
                "min_required": minimum,
            },
            score=score,
        )
    raise NoFacesInVideoError(
        "Not enough frames contained a detectable face.",
        details={
            "frames_sampled": len(results),
            "frames_with_face": len(usable),
            "min_required": minimum,
        },
    )


def _best_usable(frames: list[FrameEmbedding]) -> FrameEmbedding:
    return max(frames, key=lambda row: row.face.det_score if row.face else -1.0)


def _frame_image(video: VideoFrames, frame_index: int):
    position = video.sampled_indices.index(frame_index)
    return video.frames[position]


@router.post(
    "/video/enroll",
    response_model=VideoEnrollResponse,
    responses=_VIDEO_ERROR_RESPONSES,
    summary="Enroll a face from a video clip (aggregates a robust embedding)",
)
async def video_enroll(
    request: Request,
    file: UploadFile | None = File(default=None),
    sample_fps: float | None = Query(default=None, gt=0.0, le=30.0),
    max_frames: int | None = Query(default=None, ge=1, le=1024),
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
    _principal: RegisteredKey = Depends(require_any_scope("video", "embed")),
) -> VideoEnrollResponse:
    payload = await load_video_from_request(
        request, file=file, max_bytes=settings.max_video_bytes()
    )
    fps, frames_cap = _resolved_sampling(settings, sample_fps=sample_fps, max_frames=max_frames)
    video = await _sample_video(payload, settings=settings, sample_fps=fps, max_frames=frames_cap)
    per_frame = await _embed_video_frames(engine, video, settings=settings)
    faces = _usable_frames(per_frame, minimum=settings.video_min_frames_with_face)

    embeddings = [row.face.embedding for row in faces if row.face and row.face.embedding]
    aggregated = aggregate_embeddings(embeddings)
    avg_det = sum(row.face.det_score for row in faces if row.face) / len(faces)
    model_id, model_version = identity_of(engine)
    best = _best_usable(faces)
    liveness = apply_liveness(
        mode=settings.liveness_mode,
        checker=resolve_liveness_checker(request.app.state, settings),
        image_bgr=_frame_image(video, best.frame_index),
        face=best.face,  # type: ignore[arg-type]
        request_id=request_id_of(request),
        model_id=model_id,
    )
    set_audit(request, decision="enrolled", score=avg_det, model_id=model_id)
    assert best.quality is not None  # noqa: S101
    assert best.face is not None  # noqa: S101
    return VideoEnrollResponse(
        embedding=aggregated,
        embedding_dim=len(aggregated),
        frames_sampled=len(per_frame),
        frames_with_face=len(faces),
        avg_det_score=avg_det,
        source_fps=video.source_fps,
        source_frame_count=video.source_frame_count,
        model_id=model_id or "",
        model_version=model_version or "",
        quality=QualityOut.model_validate(best.quality.public_dict()),
        liveness=LivenessOut.model_validate(liveness.public_dict()),
    )


@router.post(
    "/video/identify",
    response_model=VideoIdentifyResponse,
    responses=_VIDEO_ERROR_RESPONSES,
    summary="Identify a face from a video clip against candidate embeddings (1:N)",
)
async def video_identify(
    payload: VideoIdentifyJsonRequest,
    request: Request,
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
    _principal: RegisteredKey = Depends(require_any_scope("video", "identify")),
) -> VideoIdentifyResponse:
    if len(payload.candidates) > settings.max_identify_candidates:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Too many candidates: {len(payload.candidates)} > "
                f"{settings.max_identify_candidates}"
            ),
        )

    model_id, _version = identity_of(engine)
    ensure_active_model(model_id, [candidate.model_id for candidate in payload.candidates])
    fps, frames_cap = _resolved_sampling(
        settings, sample_fps=payload.sample_fps, max_frames=payload.max_frames
    )
    video_payload = VideoPayload(
        data=decode_video_base64(payload.video_base64, max_bytes=settings.max_video_bytes()),
        suffix=".mp4",
    )
    video = await _sample_video(
        video_payload, settings=settings, sample_fps=fps, max_frames=frames_cap
    )
    per_frame = await _embed_video_frames(engine, video, settings=settings)
    faces = _usable_frames(per_frame, minimum=settings.video_min_frames_with_face)

    embeddings = [row.face.embedding for row in faces if row.face and row.face.embedding]
    aggregated = aggregate_embeddings(embeddings)
    threshold = payload.threshold if payload.threshold is not None else settings.match_threshold
    candidate_tuples = [
        (candidate.user_id, candidate.embedding) for candidate in payload.candidates
    ]
    ranked = rank_candidates(aggregated, candidate_tuples, top_k=payload.top_k, threshold=threshold)
    matches = [
        IdentifyMatch(user_id=user_id, similarity=sim, is_match=is_match)
        for user_id, sim, is_match in ranked
    ]
    best_match = matches[0] if matches and matches[0].is_match else None
    best_frame = _best_usable(faces)
    liveness = apply_liveness(
        mode=settings.liveness_mode,
        checker=resolve_liveness_checker(request.app.state, settings),
        image_bgr=_frame_image(video, best_frame.frame_index),
        face=best_frame.face,  # type: ignore[arg-type]
        request_id=request_id_of(request),
        model_id=model_id,
    )
    top_score = matches[0].similarity if matches else None
    set_audit(
        request,
        decision="match" if best_match is not None else "no_match",
        score=top_score,
        model_id=model_id,
    )
    assert best_frame.quality is not None  # noqa: S101
    assert best_frame.face is not None  # noqa: S101
    return VideoIdentifyResponse(
        frames_sampled=len(per_frame),
        frames_with_face=len(faces),
        threshold=threshold,
        matches=matches,
        best_match=best_match,
        model_id=model_id or "",
        quality=QualityOut.model_validate(best_frame.quality.public_dict()),
        liveness=LivenessOut.model_validate(liveness.public_dict()),
    )
