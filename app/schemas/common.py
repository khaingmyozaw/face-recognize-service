"""Shared Pydantic schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class BoundingBox(BaseModel):
    """Face bounding box in pixel coordinates (x1,y1) top-left, (x2,y2) bottom-right."""

    model_config = ConfigDict(extra="forbid")

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


class FaceRecordOut(BaseModel):
    """Public representation of a detected face."""

    model_config = ConfigDict(extra="forbid")

    bbox: BoundingBox
    landmarks: list[tuple[float, float]] = Field(
        default_factory=list,
        description="5-point landmarks (left-eye, right-eye, nose, left-mouth, right-mouth).",
    )
    det_score: float = Field(..., ge=0.0, le=1.0)
    age: int | None = None
    gender: str | None = Field(None, description='"M" or "F" if available.')
    embedding: list[float] | None = None


class ErrorPayload(BaseModel):
    code: str
    message: str
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorPayload


class QualityOut(BaseModel):
    """Quality metrics for the face that was embedded. Present on success only."""

    model_config = ConfigDict(extra="forbid")

    accepted: bool
    face_size: float | None = None
    det_score: float | None = None
    blur: float | None = None
    brightness: float | None = None
    roll_deg: float | None = None
    yaw: float | None = None
    pitch: float | None = None


class LivenessOut(BaseModel):
    """Liveness hook result. ``live`` is null when the mode is ``off``."""

    model_config = ConfigDict(extra="forbid")

    mode: str
    live: bool | None = None
    score: float | None = Field(None, ge=0.0, le=1.0)
    reason: str | None = None
    checker: str | None = None


class ImageBase64Request(BaseModel):
    """Reusable JSON body for endpoints that accept a single base64 image."""

    model_config = ConfigDict(extra="forbid")

    image_base64: str = Field(..., min_length=8)
