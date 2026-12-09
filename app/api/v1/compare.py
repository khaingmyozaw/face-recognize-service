"""Endpoints: POST /v1/compare - similarity between two embeddings or two images."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Request

from app.api.deps import get_engine, request_id_of, require_scope, set_audit
from app.config import Settings, get_settings
from app.schemas.common import ErrorResponse, LivenessOut
from app.schemas.compare import (
    CompareEmbeddingsRequest,
    CompareImagesRequest,
    CompareResponse,
)
from app.services.face_engine import FaceEngine
from app.services.image_service import decode_image_base64
from app.services.liveness import LivenessResult
from app.services.model_identity import ensure_same_model, identity_of
from app.services.pipeline import assess_still_image, resolve_liveness_checker
from app.services.similarity_service import cosine_similarity

router = APIRouter(tags=["face"], dependencies=[Depends(require_scope("compare"))])


@router.post(
    "/compare",
    response_model=CompareResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
    summary="Compare two embeddings (cosine similarity)",
)
async def compare_embeddings(
    payload: CompareEmbeddingsRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
) -> CompareResponse:
    shared_model = ensure_same_model(payload.model_id_a, payload.model_id_b)
    threshold = payload.threshold if payload.threshold is not None else settings.match_threshold
    similarity = cosine_similarity(payload.embedding_a, payload.embedding_b)
    decision = "match" if similarity >= threshold else "no_match"
    set_audit(request, decision=decision, score=similarity, model_id=shared_model)
    return CompareResponse(
        similarity=similarity,
        threshold=threshold,
        is_match=similarity >= threshold,
        model_id=shared_model,
        liveness=None,
    )


@router.post(
    "/compare/images",
    response_model=CompareResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
    summary="Compare two images (extracts embeddings first)",
)
async def compare_images(
    payload: CompareImagesRequest,
    request: Request,
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> CompareResponse:
    threshold = payload.threshold if payload.threshold is not None else settings.match_threshold
    max_bytes = settings.max_image_bytes()
    model_id, _version = identity_of(engine)
    checker = resolve_liveness_checker(request.app.state, settings)
    request_id = request_id_of(request)

    img_a = decode_image_base64(payload.image_a_base64, max_bytes=max_bytes)
    img_b = decode_image_base64(payload.image_b_base64, max_bytes=max_bytes)

    left = await asyncio.to_thread(
        assess_still_image,
        engine,
        img_a,
        settings=settings,
        checker=checker,
        request_id=request_id,
        model_id=model_id,
    )
    right = await asyncio.to_thread(
        assess_still_image,
        engine,
        img_b,
        settings=settings,
        checker=checker,
        request_id=request_id,
        model_id=model_id,
    )
    assert left.face.embedding is not None and right.face.embedding is not None  # noqa: S101
    similarity = cosine_similarity(left.face.embedding, right.face.embedding)
    decision = "match" if similarity >= threshold else "no_match"
    set_audit(request, decision=decision, score=similarity, model_id=model_id)
    return CompareResponse(
        similarity=similarity,
        threshold=threshold,
        is_match=similarity >= threshold,
        model_id=model_id,
        liveness=LivenessOut.model_validate(
            _stricter_liveness(left.liveness, right.liveness).public_dict()
        ),
    )


def _stricter_liveness(left: LivenessResult, right: LivenessResult) -> LivenessResult:
    """Report the weaker of two liveness results."""
    if left.live is False or right.live is False:
        failed = left if left.live is False else right
        scores = [score for score in (left.score, right.score) if score is not None]
        score = min(scores) if scores else failed.score
        return LivenessResult(
            mode=failed.mode,
            live=False,
            score=score,
            reason=failed.reason,
            checker=failed.checker,
        )
    if left.live is True and right.live is True:
        scores = [score for score in (left.score, right.score) if score is not None]
        return LivenessResult(
            mode=left.mode,
            live=True,
            score=min(scores) if scores else None,
            reason=None,
            checker=left.checker,
        )
    return left
