"""Schemas for the /v1/detect endpoint."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import FaceRecordOut


class DetectResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    face_count: int = Field(..., ge=0)
    faces: list[FaceRecordOut]
