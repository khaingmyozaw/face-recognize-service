"""Schemas for the /v1/compare endpoint."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CompareEmbeddingsRequest(BaseModel):
    """Compare two pre-computed embeddings."""

    model_config = ConfigDict(extra="forbid")

    embedding_a: list[float] = Field(..., min_length=1)
    embedding_b: list[float] = Field(..., min_length=1)
    threshold: float | None = Field(
        None,
        ge=-1.0,
        le=1.0,
        description="Override MATCH_THRESHOLD for this call.",
    )

    @model_validator(mode="after")
    def _check_same_length(self) -> "CompareEmbeddingsRequest":
        if len(self.embedding_a) != len(self.embedding_b):
            raise ValueError("embedding_a and embedding_b must have the same length")
        return self


class CompareImagesRequest(BaseModel):
    """Compare two images (as base64) directly."""

    model_config = ConfigDict(extra="forbid")

    image_a_base64: str = Field(..., min_length=8)
    image_b_base64: str = Field(..., min_length=8)
    threshold: float | None = Field(None, ge=-1.0, le=1.0)


class CompareResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    similarity: float = Field(..., ge=-1.0, le=1.0)
    threshold: float = Field(..., ge=-1.0, le=1.0)
    is_match: bool
