"""Endpoints: POST /v1/compare - similarity between two embeddings or two images."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends

from app.api.deps import get_engine, require_api_key
from app.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.compare import (
    CompareEmbeddingsRequest,
    CompareImagesRequest,
    CompareResponse,
)
from app.services.face_engine import FaceEngine
from app.services.face_service import embedding_from_image
from app.services.image_service import decode_image_base64
from app.services.similarity_service import cosine_similarity

router = APIRouter(tags=["face"], dependencies=[Depends(require_api_key)])


@router.post(
    "/compare",
    response_model=CompareResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Compare two embeddings (cosine similarity)",
)
async def compare_embeddings(
    payload: CompareEmbeddingsRequest,
    settings: Settings = Depends(get_settings),
) -> CompareResponse:
    threshold = payload.threshold if payload.threshold is not None else settings.match_threshold
    similarity = cosine_similarity(payload.embedding_a, payload.embedding_b)
    return CompareResponse(
        similarity=similarity,
        threshold=threshold,
        is_match=similarity >= threshold,
    )


@router.post(
    "/compare/images",
    response_model=CompareResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Compare two images (extracts embeddings first)",
)
async def compare_images(
    payload: CompareImagesRequest,
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> CompareResponse:
    threshold = payload.threshold if payload.threshold is not None else settings.match_threshold
    max_bytes = settings.max_image_bytes()

    img_a = decode_image_base64(payload.image_a_base64, max_bytes=max_bytes)
    img_b = decode_image_base64(payload.image_b_base64, max_bytes=max_bytes)

    face_a, _ = await asyncio.to_thread(
        embedding_from_image,
        engine,
        img_a,
        min_confidence=settings.min_face_confidence,
    )
    face_b, _ = await asyncio.to_thread(
        embedding_from_image,
        engine,
        img_b,
        min_confidence=settings.min_face_confidence,
    )
    assert face_a.embedding is not None and face_b.embedding is not None  # noqa: S101
    similarity = cosine_similarity(face_a.embedding, face_b.embedding)
    return CompareResponse(
        similarity=similarity,
        threshold=threshold,
        is_match=similarity >= threshold,
    )
