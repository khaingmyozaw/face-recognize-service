"""Schemas for the /v1/video/* endpoints."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import LivenessOut, QualityOut
from app.schemas.identify import Candidate, IdentifyMatch


class VideoSamplingOptions(BaseModel):
    """Optional overrides for how a video is sampled."""

    model_config = ConfigDict(extra="forbid")

    sample_fps: float | None = Field(
        None,
        gt=0.0,
        le=30.0,
        description=(
            "Frames-per-second to sample from the source video. Defaults to VIDEO_SAMPLE_FPS."
        ),
    )
    max_frames: int | None = Field(
        None,
        ge=1,
        le=1024,
        description="Hard cap on frames processed. Defaults to VIDEO_MAX_FRAMES.",
    )


class VideoEnrollJsonRequest(VideoSamplingOptions):
    """JSON body for POST /v1/video/enroll when not using multipart."""

    video_base64: str = Field(..., min_length=8)


class VideoEnrollResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    embedding: list[float] = Field(..., description="L2-normalized aggregated embedding.")
    embedding_dim: int = Field(..., gt=0)
    frames_sampled: int = Field(..., ge=1, description="Total frames pulled from the source video.")
    frames_with_face: int = Field(..., ge=1, description="Sampled frames that contained a face.")
    avg_det_score: float = Field(..., ge=0.0, le=1.0)
    source_fps: float = Field(..., ge=0.0)
    source_frame_count: int = Field(..., ge=0)
    model_id: str
    model_version: str
    quality: QualityOut
    liveness: LivenessOut


class VideoIdentifyJsonRequest(VideoSamplingOptions):
    """JSON body for POST /v1/video/identify when not using multipart."""

    video_base64: str = Field(..., min_length=8)
    candidates: list[Candidate] = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=100)
    threshold: float | None = Field(None, ge=-1.0, le=1.0)


class VideoIdentifyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    frames_sampled: int = Field(..., ge=1)
    frames_with_face: int = Field(..., ge=1)
    threshold: float = Field(..., ge=-1.0, le=1.0)
    matches: list[IdentifyMatch]
    best_match: IdentifyMatch | None = None
    model_id: str
    quality: QualityOut
    liveness: LivenessOut
