"""Endpoint: POST /v1/embed - return an embedding for the primary face."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile

from app.api.deps import get_engine, require_api_key
from app.api.v1._image_input import load_image_from_request
from app.config import Settings, get_settings
from app.schemas.common import BoundingBox, ErrorResponse
from app.schemas.embed import EmbedResponse, SelectionStrategy
from app.services.face_engine import FaceEngine
from app.services.face_service import embedding_from_image

router = APIRouter(tags=["face"], dependencies=[Depends(require_api_key)])


@router.post(
    "/embed",
    response_model=EmbedResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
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
    face, total = await asyncio.to_thread(
        embedding_from_image,
        engine,
        image_bgr,
        min_confidence=settings.min_face_confidence,
        strategy=strategy,
    )
    assert face.embedding is not None  # noqa: S101 - guaranteed by service
    x1, y1, x2, y2 = face.bbox
    return EmbedResponse(
        embedding=list(face.embedding),
        embedding_dim=len(face.embedding),
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        det_score=face.det_score,
        face_count=total,
        selected_strategy=strategy,
    )
