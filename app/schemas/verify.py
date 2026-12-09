"""Schemas for the /v1/verify endpoint."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import LivenessOut, QualityOut


class VerifyRequest(BaseModel):
    """Verify an image against a single stored embedding (1:1 match)."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    image_base64: str = Field(..., min_length=8)
    embedding: list[float] = Field(..., min_length=1)
    threshold: float | None = Field(None, ge=-1.0, le=1.0)
    model_id: str | None = Field(
        None,
        description="Model id stored with the embedding. Must match the active model when set.",
    )
    subject_id: str | None = Field(
        None,
        min_length=1,
        max_length=128,
        description="Caller-supplied subject id used for verify attempt rate limiting.",
    )


class VerifyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    similarity: float = Field(..., ge=-1.0, le=1.0)
    threshold: float = Field(..., ge=-1.0, le=1.0)
    is_match: bool
    face_count: int = Field(..., ge=1)
    model_id: str
    quality: QualityOut
    liveness: LivenessOut
