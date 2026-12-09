"""Audit log lines are JSON and contain no images, embeddings, or secrets."""

from __future__ import annotations

import json
import logging

from fastapi.testclient import TestClient

from tests.conftest import API_KEY, AUTH_HEADERS

_AUDIT_KEYS = {
    "event",
    "request_id",
    "key_name",
    "endpoint",
    "decision",
    "score",
    "model_id",
    "latency_ms",
    "status",
}


def _audit_events(captured: str) -> list[dict]:
    events = []
    for line in captured.splitlines():
        text = line.strip()
        if not text.startswith("{"):
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        if payload.get("event") == "audit":
            events.append(payload)
    return events


def test_verify_writes_an_audit_event_without_secrets(
    client: TestClient,
    jpeg_base64: str,
    sample_embedding: list[float],
    caplog,
) -> None:
    caplog.set_level(logging.INFO, logger="app.audit")
    sentinel = 0.314159265358
    embedding = list(sample_embedding)
    embedding[0] = sentinel
    response = client.post(
        "/v1/verify",
        headers={**AUTH_HEADERS, "X-Request-ID": "req-audit-1"},
        json={"image_base64": jpeg_base64, "embedding": embedding, "subject_id": "user-123"},
    )
    assert response.status_code == 200, response.text
    assert response.headers["x-request-id"] == "req-audit-1"

    captured = "\n".join(record.getMessage() for record in caplog.records)
    events = _audit_events(captured)
    assert events, captured
    event = events[-1]
    assert set(event) == _AUDIT_KEYS
    assert event["request_id"] == "req-audit-1"
    assert event["key_name"] == "default"
    assert event["endpoint"].endswith("/v1/verify")
    assert event["decision"] in {"match", "no_match"}
    assert event["model_id"] == "fake"
    assert event["status"] == 200
    assert isinstance(event["latency_ms"], float)
    assert event["score"] is not None

    assert API_KEY not in captured
    assert jpeg_base64[:48] not in captured
    assert "0.314159265358" not in captured
    assert "user-123" not in captured
    assert "embedding" not in json.dumps(event)


def test_health_is_not_audited(client: TestClient, caplog) -> None:
    caplog.set_level(logging.INFO, logger="app.audit")
    assert client.get("/health").status_code == 200
    captured = "\n".join(record.getMessage() for record in caplog.records)
    events = _audit_events(captured)
    assert events == []
