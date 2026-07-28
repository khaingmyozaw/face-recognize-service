"""Endpoint: POST /v1/detect - list all faces in an image."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, File, Request, UploadFile

from app.api.deps import get_engine, require_api_key
from app.api.v1._image_input import load_image_from_request
from app.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.detect import DetectResponse
from app.services.face_engine import FaceEngine
from app.services.face_service import detect_faces, to_face_record_out

router = APIRouter(tags=["face"], dependencies=[Depends(require_api_key)])


@router.post(
    "/detect",
    response_model=DetectResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
    summary="Detect all faces in an image",
)
async def detect(
    request: Request,
    file: UploadFile | None = File(default=None),
    engine: FaceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> DetectResponse:
    image_bgr = await load_image_from_request(
        request, file=file, max_bytes=settings.max_image_bytes()
    )
    faces = await asyncio.to_thread(
        detect_faces,
        engine,
        image_bgr,
        min_confidence=settings.min_face_confidence,
        with_embedding=False,
    )
    return DetectResponse(
        face_count=len(faces),
        faces=[to_face_record_out(f) for f in faces],
    )
