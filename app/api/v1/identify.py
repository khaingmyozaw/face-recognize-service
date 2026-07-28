"""Endpoint: POST /v1/identify - 1:N match of an image against candidate embeddings."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import get_engine, require_api_key
from app.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.identify import (
    IdentifyMatch,
    IdentifyRequest,
    IdentifyResponse,
)
from app.services.face_engine import FaceEngine
from app.services.face_service import embedding_from_image
from app.services.image_service import decode_image_base64
from app.services.similarity_service import rank_candidates

router = APIRouter(tags=["face"], dependencies=[Depends(require_api_key)])


@router.post(
    "/identify",
    response_model=IdentifyResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Identify a face among a set of candidates (1:N)",
)
async def identify(
    payload: IdentifyRequest,
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> IdentifyResponse:
    if len(payload.candidates) > settings.max_identify_candidates:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"Too many candidates: {len(payload.candidates)} > "
                f"{settings.max_identify_candidates}"
            ),
        )

    threshold = payload.threshold if payload.threshold is not None else settings.match_threshold
    image_bgr = decode_image_base64(payload.image_base64, max_bytes=settings.max_image_bytes())
    face, total = await asyncio.to_thread(
        embedding_from_image,
        engine,
        image_bgr,
        min_confidence=settings.min_face_confidence,
    )
    assert face.embedding is not None  # noqa: S101

    candidate_tuples = [(c.user_id, c.embedding) for c in payload.candidates]
    ranked = rank_candidates(
        face.embedding,
        candidate_tuples,
        top_k=payload.top_k,
        threshold=threshold,
    )
    matches = [
        IdentifyMatch(user_id=user_id, similarity=sim, is_match=is_match)
        for user_id, sim, is_match in ranked
    ]
    best = matches[0] if matches and matches[0].is_match else None
    return IdentifyResponse(
        face_count=total,
        threshold=threshold,
        matches=matches,
        best_match=best,
    )
