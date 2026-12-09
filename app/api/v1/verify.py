"""Endpoint: POST /v1/verify - 1:1 match of a live image against a stored embedding."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Request

from app.api.deps import (
    enforce_verify_subject_limit,
    get_engine,
    request_id_of,
    require_scope,
    set_audit,
)
from app.config import Settings, get_settings
from app.core.api_keys import RegisteredKey
from app.schemas.common import ErrorResponse, LivenessOut, QualityOut
from app.schemas.verify import VerifyRequest, VerifyResponse
from app.services.face_engine import FaceEngine
from app.services.image_service import decode_image_base64
from app.services.model_identity import ensure_active_model, identity_of
from app.services.pipeline import assess_still_image, resolve_liveness_checker
from app.services.similarity_service import cosine_similarity

router = APIRouter(tags=["face"])


@router.post(
    "/verify",
    response_model=VerifyResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
    summary="Verify an image against a stored embedding (1:1)",
)
async def verify(
    payload: VerifyRequest,
    request: Request,
    principal: RegisteredKey = Depends(require_scope("verify")),
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> VerifyResponse:
    subject_id = payload.subject_id.strip() if payload.subject_id else None
    enforce_verify_subject_limit(request, principal, settings, subject_id or None)
    model_id, _version = identity_of(engine)
    ensure_active_model(model_id, [payload.model_id])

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
    similarity = cosine_similarity(assessment.face.embedding, payload.embedding)
    is_match = similarity >= threshold
    set_audit(
        request,
        decision="match" if is_match else "no_match",
        score=similarity,
        model_id=model_id,
    )
    return VerifyResponse(
        similarity=similarity,
        threshold=threshold,
        is_match=is_match,
        face_count=assessment.face_count,
        model_id=model_id or "",
        quality=QualityOut.model_validate(assessment.quality.public_dict()),
        liveness=LivenessOut.model_validate(assessment.liveness.public_dict()),
    )
