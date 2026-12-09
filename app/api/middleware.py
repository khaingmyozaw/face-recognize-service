"""Request id, audit log, and Prometheus metrics for every HTTP request."""

from __future__ import annotations

import re
import time
import uuid

from starlette.datastructures import MutableHeaders, State
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.audit import write_audit
from app.core.metrics import record_http_request
from app.services.model_identity import identity_of

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_SKIP_AUDIT = {"/health", "/metrics"}
_STATUS_DECISIONS = {
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    413: "payload_too_large",
    422: "unprocessable_entity",
    429: "rate_limited",
    500: "internal_error",
    503: "service_unavailable",
}


class RequestContextMiddleware:
    """Outermost HTTP middleware: assign a request id, then log and measure."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _request_id(scope)
        if not isinstance(scope.get("state"), State):
            scope["state"] = State()
        scope["state"].request_id = request_id
        status_holder = {"code": 500}
        started = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status_holder["code"] = int(message["status"])
                headers = MutableHeaders(scope=message)
                headers.append("x-request-id", request_id)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            latency_s = time.perf_counter() - started
            _finish(scope, Request(scope), status_holder["code"], latency_s)


def _finish(scope: Scope, request: Request, status: int, latency_s: float) -> None:
    method = str(scope.get("method", "GET"))
    # Use the request path when a route matched. Our routes have no path
    # parameters, and the mounted route object only carries the sub-router path.
    if scope.get("route") is None:
        path = "unmatched"
    else:
        path = scope.get("path") or "unmatched"
    decision = getattr(request.state, "audit_decision", None)
    if not decision:
        if status < 400:
            decision = "ok"
        else:
            decision = _STATUS_DECISIONS.get(status, "error")
    score = getattr(request.state, "audit_score", None)
    model_id = getattr(request.state, "audit_model_id", None)
    if not model_id:
        model_id, _version = identity_of(getattr(request.app.state, "engine", None))
    raw_path = scope.get("path", "")
    if raw_path not in _SKIP_AUDIT and method != "OPTIONS":
        write_audit(
            request_id=request.state.request_id,
            key_name=getattr(request.state, "api_key_name", None),
            endpoint=f"{method} {path}",
            decision=str(decision),
            score=score if isinstance(score, (int, float)) else None,
            model_id=model_id,
            latency_ms=latency_s * 1000.0,
            status=status,
        )
    record_http_request(
        method=method,
        path=path,
        status=status,
        latency_seconds=latency_s,
        decision=str(decision),
    )


def _request_id(scope: Scope) -> str:
    for key, value in scope.get("headers") or []:
        if key.lower() != b"x-request-id":
            continue
        text = value.decode("latin-1", errors="ignore").strip()
        if _REQUEST_ID_RE.fullmatch(text):
            return text
        break
    return uuid.uuid4().hex
