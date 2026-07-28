"""Schemas for the /v1/embed endpoint."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import BoundingBox

SelectionStrategy = Literal["largest", "highest_score"]


class EmbedResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    embedding: list[float] = Field(..., description="L2-normalized face embedding.")
    embedding_dim: int = Field(..., gt=0)
    bbox: BoundingBox
    det_score: float = Field(..., ge=0.0, le=1.0)
    face_count: int = Field(..., ge=1, description="Total faces detected in the image.")
    selected_strategy: SelectionStrategy
