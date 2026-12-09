"""Prometheus metrics for request volume, latency, and decisions.

A private registry is used so tests can import the app more than once
without colliding with the process-wide default registry.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry()

REQUESTS = Counter(
    "facerec_http_requests_total",
    "HTTP requests handled by the face recognition service.",
    ("method", "path", "status"),
    registry=REGISTRY,
)
LATENCY = Histogram(
    "facerec_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ("method", "path"),
    registry=REGISTRY,
)
DECISIONS = Counter(
    "facerec_decisions_total",
    "Face-pipeline decisions by endpoint.",
    ("endpoint", "decision"),
    registry=REGISTRY,
)


def record_http_request(
    *,
    method: str,
    path: str,
    status: int,
    latency_seconds: float,
    decision: str | None,
) -> None:
    """Increment request, latency, and decision series."""
    status_label = str(status)
    REQUESTS.labels(method=method, path=path, status=status_label).inc()
    LATENCY.labels(method=method, path=path).observe(max(0.0, latency_seconds))
    if decision:
        DECISIONS.labels(endpoint=f"{method} {path}", decision=decision).inc()


def render_metrics() -> bytes:
    """Render the exposition text for ``GET /metrics``."""
    return generate_latest(REGISTRY)


__all__ = ["CONTENT_TYPE_LATEST", "record_http_request", "render_metrics"]
