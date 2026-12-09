"""In-process rate limits: per API key and per verify subject."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import get_settings
from app.core.rate_limit import SlidingWindowRateLimiter
from tests.conftest import AUTH_HEADERS


def test_sliding_window_expires_and_can_be_disabled() -> None:
    now = {"t": 0.0}
    limiter = SlidingWindowRateLimiter(clock=lambda: now["t"])
    assert limiter.hit("bucket", limit=0, window_seconds=10).allowed is True

    assert limiter.hit("bucket", limit=1, window_seconds=10).allowed is True
    denied = limiter.hit("bucket", limit=1, window_seconds=10)
    assert denied.allowed is False
    assert denied.retry_after == 10

    now["t"] = 10.0
    assert limiter.hit("bucket", limit=1, window_seconds=10).allowed is True


def test_per_key_limit_returns_retry_after(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_KEY", "2")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "60")
    get_settings.cache_clear()

    assert client.get("/v1/info", headers=AUTH_HEADERS).status_code == 200
    assert client.get("/v1/info", headers=AUTH_HEADERS).status_code == 200
    blocked = client.get("/v1/info", headers=AUTH_HEADERS)
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "rate_limited"
    assert int(blocked.headers["retry-after"]) >= 1
    assert blocked.json()["error"]["details"]["retry_after"] >= 1


def test_verify_subject_limit_is_independent_per_subject(
    client: TestClient,
    jpeg_base64: str,
    sample_embedding: list[float],
    monkeypatch,
) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_KEY", "100")
    monkeypatch.setenv("VERIFY_SUBJECT_LIMIT", "2")
    monkeypatch.setenv("VERIFY_SUBJECT_WINDOW_SECONDS", "120")
    get_settings.cache_clear()

    def verify(subject: str) -> int:
        response = client.post(
            "/v1/verify",
            headers=AUTH_HEADERS,
            json={
                "image_base64": jpeg_base64,
                "embedding": sample_embedding,
                "subject_id": subject,
            },
        )
        return response.status_code

    assert verify("alice") == 200
    assert verify("alice") == 200
    blocked = client.post(
        "/v1/verify",
        headers=AUTH_HEADERS,
        json={
            "image_base64": jpeg_base64,
            "embedding": sample_embedding,
            "subject_id": "alice",
        },
    )
    assert blocked.status_code == 429
    assert blocked.headers["retry-after"]
    assert verify("bob") == 200
