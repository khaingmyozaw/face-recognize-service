"""Schemas for the /v1/verify endpoint."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class VerifyRequest(BaseModel):
    """Verify an image against a single stored embedding (1:1 match)."""

    model_config = ConfigDict(extra="forbid")

    image_base64: str = Field(..., min_length=8)
    embedding: list[float] = Field(..., min_length=1)
    threshold: float | None = Field(None, ge=-1.0, le=1.0)


class VerifyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    similarity: float = Field(..., ge=-1.0, le=1.0)
    threshold: float = Field(..., ge=-1.0, le=1.0)
    is_match: bool
    face_count: int = Field(..., ge=1)
