"""Endpoint: POST /v1/identify - 1:N match of an image against candidate embeddings."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.deps import get_engine, request_id_of, require_scope, set_audit
from app.config import Settings, get_settings
from app.schemas.common import ErrorResponse, LivenessOut, QualityOut
from app.schemas.identify import (
    IdentifyMatch,
    IdentifyRequest,
    IdentifyResponse,
)
from app.services.face_engine import FaceEngine
from app.services.image_service import decode_image_base64
from app.services.model_identity import ensure_active_model, identity_of
from app.services.pipeline import assess_still_image, resolve_liveness_checker
from app.services.similarity_service import rank_candidates

router = APIRouter(tags=["face"], dependencies=[Depends(require_scope("identify"))])


@router.post(
    "/identify",
    response_model=IdentifyResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
    summary="Identify a face among a set of candidates (1:N)",
)
async def identify(
    payload: IdentifyRequest,
    request: Request,
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> IdentifyResponse:
    if len(payload.candidates) > settings.max_identify_candidates:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Too many candidates: {len(payload.candidates)} > "
                f"{settings.max_identify_candidates}"
            ),
        )

    model_id, _version = identity_of(engine)
    ensure_active_model(model_id, [candidate.model_id for candidate in payload.candidates])
    threshold = payload.threshold if payload.threshold is not None else settings.match_threshold
    image_bgr = decode_image_base64(payload.image_base64, max_bytes=settings.max_image_bytes())
    checker = resolve_liveness_checker(request.app.state, settings)
    assessment = await asyncio.to_thread(
        assess_still_image,
        engine,
        image_bgr,
        settings=settings,
        checker=checker,
        request_id=request_id_of(request),
        model_id=model_id,
    )
    assert assessment.face.embedding is not None  # noqa: S101

    candidate_tuples = [
        (candidate.user_id, candidate.embedding) for candidate in payload.candidates
    ]
    ranked = rank_candidates(
        assessment.face.embedding,
        candidate_tuples,
        top_k=payload.top_k,
        threshold=threshold,
    )
    matches = [
        IdentifyMatch(user_id=user_id, similarity=sim, is_match=is_match)
        for user_id, sim, is_match in ranked
    ]
    best = matches[0] if matches and matches[0].is_match else None
    top_score = matches[0].similarity if matches else None
    set_audit(
        request,
        decision="match" if best is not None else "no_match",
        score=top_score,
        model_id=model_id,
    )
    return IdentifyResponse(
        face_count=assessment.face_count,
        threshold=threshold,
        matches=matches,
        best_match=best,
        model_id=model_id or "",
        quality=QualityOut.model_validate(assessment.quality.public_dict()),
        liveness=LivenessOut.model_validate(assessment.liveness.public_dict()),
    )
