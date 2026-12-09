"""Structured audit log. One JSON object per line on stdout.

The payload is limited to request metadata and the decision. Images,
embeddings, API keys, and subject ids are never written.
"""

from __future__ import annotations

import json
import logging
import math
import sys

_AUDIT_LOGGER = "app.audit"
_AUDIT_FIELDS = (
    "event",
    "request_id",
    "key_name",
    "endpoint",
    "decision",
    "score",
    "model_id",
    "latency_ms",
    "status",
)


def configure_audit_logging() -> None:
    """Attach a stdout handler that emits the log message unchanged."""
    audit = logging.getLogger(_AUDIT_LOGGER)
    audit.handlers.clear()
    audit.propagate = False
    audit.setLevel(logging.INFO)
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    audit.addHandler(handler)


def get_audit_logger() -> logging.Logger:
    return logging.getLogger(_AUDIT_LOGGER)


def write_audit(
    *,
    request_id: str,
    key_name: str | None,
    endpoint: str,
    decision: str,
    score: float | None,
    model_id: str | None,
    latency_ms: float,
    status: int,
) -> None:
    """Write one audit event. Unknown fields are not accepted."""
    payload = {
        "event": "audit",
        "request_id": request_id,
        "key_name": key_name,
        "endpoint": endpoint,
        "decision": decision,
        "score": _number(score),
        "model_id": model_id,
        "latency_ms": round(float(latency_ms), 2),
        "status": int(status),
    }
    get_audit_logger().info(json.dumps({key: payload[key] for key in _AUDIT_FIELDS}))


def log_liveness_observation(
    *,
    request_id: str | None,
    model_id: str | None,
    score: float | None,
    reason: str | None,
    checker: str | None,
) -> None:
    """Observe-mode liveness failure. Does not include pixels or embeddings."""
    payload = {
        "event": "liveness_observe",
        "request_id": request_id,
        "model_id": model_id,
        "decision": "observe",
        "score": _number(score),
        "reason": reason,
        "checker": checker,
    }
    get_audit_logger().info(json.dumps(payload, sort_keys=True))


def _number(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, 6)
