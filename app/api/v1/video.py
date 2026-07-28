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

from app.api.deps import get_engine, require_api_key
from app.api.v1._video_input import VideoPayload, load_video_from_request
from app.config import Settings, get_settings
from app.exceptions import NoFacesInVideoError
from app.schemas.common import ErrorResponse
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
from app.services.similarity_service import rank_candidates
from app.services.video_service import VideoFrames, decode_video_base64, extract_frames

router = APIRouter(tags=["video"], dependencies=[Depends(require_api_key)])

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
    engine: FaceEngine, video: VideoFrames, *, min_confidence: float
) -> list[FrameEmbedding]:
    return await asyncio.to_thread(
        embed_frames,
        engine,
        video.frames,
        video.sampled_indices,
        min_confidence=min_confidence,
    )


def _frames_with_embedding(results: list[FrameEmbedding]) -> list[FrameEmbedding]:
    return [r for r in results if r.face is not None and r.face.embedding]


def _guard_face_coverage(
    frames_with_face: list[FrameEmbedding], *, minimum: int, sampled: int
) -> None:
    if len(frames_with_face) < minimum:
        raise NoFacesInVideoError(
            "Not enough frames contained a detectable face.",
            details={
                "frames_sampled": sampled,
                "frames_with_face": len(frames_with_face),
                "min_required": minimum,
            },
        )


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
) -> VideoEnrollResponse:
    payload = await load_video_from_request(
        request, file=file, max_bytes=settings.max_video_bytes()
    )
    fps, frames_cap = _resolved_sampling(
        settings, sample_fps=sample_fps, max_frames=max_frames
    )
    video = await _sample_video(payload, settings=settings, sample_fps=fps, max_frames=frames_cap)
    per_frame = await _embed_video_frames(
        engine, video, min_confidence=settings.min_face_confidence
    )
    faces = _frames_with_embedding(per_frame)
    _guard_face_coverage(
        faces, minimum=settings.video_min_frames_with_face, sampled=len(per_frame)
    )

    embeddings = [f.face.embedding for f in faces if f.face and f.face.embedding]
    aggregated = aggregate_embeddings(embeddings)
    avg_det = sum(f.face.det_score for f in faces if f.face) / len(faces)
    return VideoEnrollResponse(
        embedding=aggregated,
        embedding_dim=len(aggregated),
        frames_sampled=len(per_frame),
        frames_with_face=len(faces),
        avg_det_score=avg_det,
        source_fps=video.source_fps,
        source_frame_count=video.source_frame_count,
    )


@router.post(
    "/video/identify",
    response_model=VideoIdentifyResponse,
    responses=_VIDEO_ERROR_RESPONSES,
    summary="Identify a face from a video clip against candidate embeddings (1:N)",
)
async def video_identify(
    payload: VideoIdentifyJsonRequest,
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> VideoIdentifyResponse:
    if len(payload.candidates) > settings.max_identify_candidates:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"Too many candidates: {len(payload.candidates)} > "
                f"{settings.max_identify_candidates}"
            ),
        )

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
    per_frame = await _embed_video_frames(
        engine, video, min_confidence=settings.min_face_confidence
    )
    faces = _frames_with_embedding(per_frame)
    _guard_face_coverage(
        faces, minimum=settings.video_min_frames_with_face, sampled=len(per_frame)
    )

    embeddings = [f.face.embedding for f in faces if f.face and f.face.embedding]
    aggregated = aggregate_embeddings(embeddings)
    threshold = payload.threshold if payload.threshold is not None else settings.match_threshold
    candidate_tuples = [(c.user_id, c.embedding) for c in payload.candidates]
    ranked = rank_candidates(
        aggregated, candidate_tuples, top_k=payload.top_k, threshold=threshold
    )
    matches = [
        IdentifyMatch(user_id=user_id, similarity=sim, is_match=is_match)
        for user_id, sim, is_match in ranked
    ]
    best = matches[0] if matches and matches[0].is_match else None
    return VideoIdentifyResponse(
        frames_sampled=len(per_frame),
        frames_with_face=len(faces),
        threshold=threshold,
        matches=matches,
        best_match=best,
    )
