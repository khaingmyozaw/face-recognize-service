"""Global exception handlers producing a consistent JSON error envelope."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import get_logger
from app.exceptions import ServiceError

logger = get_logger(__name__)


def _envelope(code: str, message: str, details: dict | None = None) -> dict:
    payload: dict = {"error": {"code": code, "message": message}}
    if details:
        payload["error"]["details"] = details
    return payload


async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
    logger.info("Service error: %s (%s)", exc.message, exc.code)
    _remember_decision(request, decision=exc.code, score=exc.score)
    return JSONResponse(
        status_code=exc.http_status,
        content=_envelope(exc.code, exc.message, exc.details),
        headers=exc.headers,
    )


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    code = _http_code_from_status(exc.status_code)
    message = exc.detail if isinstance(exc.detail, str) else "HTTP error"
    _remember_decision(request, decision=code, score=None)
    return JSONResponse(
        status_code=exc.status_code,
        content=_envelope(code, message),
        headers=exc.headers,
    )


async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    # ``exc.errors()`` may include non-serializable objects (e.g. raw exceptions
    # inside ``ctx``); ``jsonable_encoder`` collapses them into safe primitives.
    safe_errors = jsonable_encoder(exc.errors(), custom_encoder={Exception: str})
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=_envelope(
            "validation_error",
            "Request validation failed.",
            {"errors": safe_errors},
        ),
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception")
    _remember_decision(request, decision="internal_error", score=None)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=_envelope("internal_error", "Internal server error."),
    )


def _remember_decision(request: Request, *, decision: str, score: float | None) -> None:
    """Let the audit middleware emit the error code without reading the body."""
    if getattr(request.state, "audit_decision", None) is None:
        request.state.audit_decision = decision
    if score is not None and getattr(request.state, "audit_score", None) is None:
        request.state.audit_score = score


def _http_code_from_status(status_code: int) -> str:
    mapping = {
        400: "bad_request",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        405: "method_not_allowed",
        413: "payload_too_large",
        415: "unsupported_media_type",
        422: "unprocessable_entity",
        429: "too_many_requests",
        500: "internal_error",
        501: "not_implemented",
        503: "service_unavailable",
    }
    return mapping.get(status_code, "http_error")


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all exception handlers to the FastAPI application."""
    app.add_exception_handler(ServiceError, service_error_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
