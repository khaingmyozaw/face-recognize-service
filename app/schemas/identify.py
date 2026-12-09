"""Schemas for the /v1/identify endpoint."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import LivenessOut, QualityOut


class Candidate(BaseModel):
    """A stored user + embedding to compare the query image against."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    user_id: str = Field(..., min_length=1, max_length=128)
    embedding: list[float] = Field(..., min_length=1)
    model_id: str | None = Field(
        None,
        description="Model that produced this stored embedding. Rejected when it differs.",
    )


class IdentifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_base64: str = Field(..., min_length=8)
    candidates: list[Candidate] = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=100)
    threshold: float | None = Field(None, ge=-1.0, le=1.0)


class IdentifyMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    similarity: float
    is_match: bool


class IdentifyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    face_count: int = Field(..., ge=1)
    threshold: float = Field(..., ge=-1.0, le=1.0)
    matches: list[IdentifyMatch]
    best_match: IdentifyMatch | None = None
    model_id: str
    quality: QualityOut
    liveness: LivenessOut
