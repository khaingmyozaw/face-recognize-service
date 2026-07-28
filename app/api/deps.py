"""Shared FastAPI dependencies (auth, engine access)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import Depends, Header, HTTPException, Request, status

from app.config import Settings, get_settings
from app.core.security import api_key_matches

if TYPE_CHECKING:
    from app.services.face_engine import FaceEngine


API_KEY_HEADER = "X-API-Key"


def require_api_key(
    x_api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    settings: Settings = Depends(get_settings),
) -> None:
    """Reject the request unless a valid API key is provided."""
    if not api_key_matches(x_api_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": API_KEY_HEADER},
        )


def get_engine(request: Request) -> "FaceEngine":
    """Return the singleton FaceEngine attached to app.state."""
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Face engine not initialized.",
        )
    return engine
