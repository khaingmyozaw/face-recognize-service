"""Video enrollment endpoints - stubbed (501) for future work."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import require_api_key
from app.exceptions import NotImplementedYetError
from app.schemas.common import ErrorResponse

router = APIRouter(
    tags=["video (future)"],
    dependencies=[Depends(require_api_key)],
)


@router.post(
    "/video/enroll",
    responses={
        401: {"model": ErrorResponse},
        501: {"model": ErrorResponse},
    },
    summary="Enroll a face from a video clip (not yet implemented)",
    status_code=501,
)
async def video_enroll() -> dict:
    raise NotImplementedYetError(
        "Video enrollment is planned for a future release.",
        details={"tracked_in": "roadmap"},
    )


@router.post(
    "/video/identify",
    responses={
        401: {"model": ErrorResponse},
        501: {"model": ErrorResponse},
    },
    summary="Identify a face from a video clip (not yet implemented)",
    status_code=501,
)
async def video_identify() -> dict:
    raise NotImplementedYetError(
        "Video identification is planned for a future release.",
        details={"tracked_in": "roadmap"},
    )
