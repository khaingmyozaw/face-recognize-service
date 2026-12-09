"""Endpoint: POST /v1/detect - list all faces in an image."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, File, Request, UploadFile

from app.api.deps import get_engine, require_scope, set_audit
from app.api.v1._image_input import load_image_from_request
from app.config import Settings, get_settings
from app.schemas.common import ErrorResponse
from app.schemas.detect import DetectResponse
from app.services.face_engine import FaceEngine
from app.services.face_service import detect_faces, to_face_record_out
from app.services.model_identity import identity_of

router = APIRouter(tags=["face"], dependencies=[Depends(require_scope("detect"))])


@router.post(
    "/detect",
    response_model=DetectResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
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
    model_id, _version = identity_of(engine)
    score = max((face.det_score for face in faces), default=None)
    set_audit(request, decision="detected", score=score, model_id=model_id)
    return DetectResponse(
        face_count=len(faces),
        faces=[to_face_record_out(face) for face in faces],
    )
