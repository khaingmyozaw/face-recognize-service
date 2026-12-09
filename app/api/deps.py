"""Shared FastAPI dependencies (auth, scopes, rate limit, engine access)."""

from __future__ import annotations

from fastapi import Depends, Header, HTTPException, Request, status

from app.config import Settings, get_settings
from app.core.api_keys import RegisteredKey, load_registered_keys
from app.core.rate_limit import SlidingWindowRateLimiter
from app.core.security import match_hashed_key
from app.exceptions import RateLimitedError
from app.services.face_engine import FaceEngine

API_KEY_HEADER = "X-API-Key"


def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias=API_KEY_HEADER),
    settings: Settings = Depends(get_settings),
) -> RegisteredKey:
    """Reject the request unless a valid API key is provided, then rate-limit it."""
    keys = load_registered_keys(settings.api_key, settings.api_keys)
    principal = match_hashed_key(x_api_key, [(key.key_hash, key) for key in keys])
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": API_KEY_HEADER},
        )
    request.state.api_key_name = principal.name
    _enforce_key_limit(request, principal, settings)
    return principal


def require_scope(scope: str):
    """Require a specific scope. ``*`` on the key allows every scope."""

    def _dependency(principal: RegisteredKey = Depends(require_api_key)) -> RegisteredKey:
        if not principal.allows(scope):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"API key is not allowed to call this endpoint (missing '{scope}').",
            )
        return principal

    return _dependency


def require_any_scope(*scopes: str):
    """Require at least one of the given scopes."""

    def _dependency(principal: RegisteredKey = Depends(require_api_key)) -> RegisteredKey:
        if not any(principal.allows(scope) for scope in scopes):
            needed = ", ".join(scopes)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"API key is not allowed to call this endpoint (needs one of: {needed}).",
            )
        return principal

    return _dependency


def enforce_verify_subject_limit(
    request: Request,
    principal: RegisteredKey,
    settings: Settings,
    subject_id: str | None,
) -> None:
    """Limit verify attempts for one caller-supplied subject id."""
    if not subject_id or settings.verify_subject_limit <= 0:
        return
    limiter = _limiter(request)
    decision = limiter.hit(
        f"verify:{principal.name}:{subject_id}",
        limit=settings.verify_subject_limit,
        window_seconds=settings.verify_subject_window_seconds,
    )
    if not decision.allowed:
        raise RateLimitedError(decision.retry_after)


def set_audit(
    request: Request,
    *,
    decision: str,
    score: float | None = None,
    model_id: str | None = None,
) -> None:
    """Attach the decision the audit middleware will emit. Never pass pixels or vectors."""
    request.state.audit_decision = decision
    request.state.audit_score = score
    if model_id is not None:
        request.state.audit_model_id = model_id


def get_engine(request: Request) -> FaceEngine:
    """Return the singleton FaceEngine attached to app.state."""
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Face engine not initialized.",
        )
    return engine


def request_id_of(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def _enforce_key_limit(request: Request, principal: RegisteredKey, settings: Settings) -> None:
    # Router-level and endpoint-level dependencies can both call this.
    # Count the request once.
    if getattr(request.state, "key_rate_checked", False):
        return
    if settings.rate_limit_per_key <= 0:
        request.state.key_rate_checked = True
        return
    decision = _limiter(request).hit(
        f"key:{principal.name}",
        limit=settings.rate_limit_per_key,
        window_seconds=settings.rate_limit_window_seconds,
    )
    if not decision.allowed:
        raise RateLimitedError(decision.retry_after)
    request.state.key_rate_checked = True


def _limiter(request: Request) -> SlidingWindowRateLimiter:
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        limiter = SlidingWindowRateLimiter()
        request.app.state.rate_limiter = limiter
    return limiter
