"""Prometheus /metrics."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS


def test_metrics_are_public_and_record_decisions(
    client: TestClient, jpeg_base64: str, sample_embedding: list[float]
) -> None:
    verified = client.post(
        "/v1/verify",
        headers=AUTH_HEADERS,
        json={"image_base64": jpeg_base64, "embedding": sample_embedding},
    )
    assert verified.status_code == 200, verified.text

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert metrics.headers["content-type"].startswith("text/plain")
    body = metrics.text
    assert "facerec_http_requests_total" in body
    assert "facerec_http_request_duration_seconds" in body
    assert "facerec_decisions_total" in body
    assert 'decision="match"' in body
    assert "test-key-abcdefgh" not in body
    assert jpeg_base64[:32] not in body
