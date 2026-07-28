"""Endpoint: POST /v1/verify - 1:1 match of a live image against a stored embedding."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends

from app.api.deps import get_engine, require_api_key
from app.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.verify import VerifyRequest, VerifyResponse
from app.services.face_engine import FaceEngine
from app.services.face_service import embedding_from_image
from app.services.image_service import decode_image_base64
from app.services.similarity_service import cosine_similarity

router = APIRouter(tags=["face"], dependencies=[Depends(require_api_key)])


@router.post(
    "/verify",
    response_model=VerifyResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Verify an image against a stored embedding (1:1)",
)
async def verify(
    payload: VerifyRequest,
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> VerifyResponse:
    threshold = payload.threshold if payload.threshold is not None else settings.match_threshold
    image_bgr = decode_image_base64(payload.image_base64, max_bytes=settings.max_image_bytes())
    face, total = await asyncio.to_thread(
        embedding_from_image,
        engine,
        image_bgr,
        min_confidence=settings.min_face_confidence,
    )
    assert face.embedding is not None  # noqa: S101
    similarity = cosine_similarity(face.embedding, payload.embedding)
    return VerifyResponse(
        similarity=similarity,
        threshold=threshold,
        is_match=similarity >= threshold,
        face_count=total,
    )
