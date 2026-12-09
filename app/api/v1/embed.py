"""Endpoint: POST /v1/embed - return an embedding for the primary face."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile

from app.api.deps import get_engine, request_id_of, require_scope, set_audit
from app.api.v1._image_input import load_image_from_request
from app.config import Settings, get_settings
from app.schemas.common import BoundingBox, ErrorResponse, LivenessOut, QualityOut
from app.schemas.embed import EmbedResponse, SelectionStrategy
from app.services.face_engine import FaceEngine
from app.services.model_identity import identity_of
from app.services.pipeline import assess_still_image, resolve_liveness_checker

router = APIRouter(tags=["face"], dependencies=[Depends(require_scope("embed"))])


@router.post(
    "/embed",
    response_model=EmbedResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
    summary="Extract a face embedding from an image",
)
async def embed(
    request: Request,
    file: UploadFile | None = File(default=None),
    strategy: SelectionStrategy = Query(
        "largest",
        description="How to pick the primary face when multiple are detected.",
    ),
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> EmbedResponse:
    image_bgr = await load_image_from_request(
        request, file=file, max_bytes=settings.max_image_bytes()
    )
    model_id, model_version = identity_of(engine)
    checker = resolve_liveness_checker(request.app.state, settings)
    assessment = await asyncio.to_thread(
        assess_still_image,
        engine,
        image_bgr,
        settings=settings,
        checker=checker,
        strategy=strategy,
        request_id=request_id_of(request),
        model_id=model_id,
    )
    face = assessment.face
    assert face.embedding is not None  # noqa: S101 - guaranteed by service
    set_audit(request, decision="embedded", score=face.det_score, model_id=model_id)
    x1, y1, x2, y2 = face.bbox
    return EmbedResponse(
        embedding=list(face.embedding),
        embedding_dim=len(face.embedding),
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        det_score=face.det_score,
        face_count=assessment.face_count,
        selected_strategy=strategy,
        model_id=model_id or "",
        model_version=model_version or "",
        quality=QualityOut.model_validate(assessment.quality.public_dict()),
        liveness=LivenessOut.model_validate(assessment.liveness.public_dict()),
    )
