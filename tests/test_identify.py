"""Tests for POST /v1/verify and POST /v1/identify."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS


def test_verify_match(
    client: TestClient, jpeg_base64: str, sample_embedding: list[float]
) -> None:
    resp = client.post(
        "/v1/verify",
        headers=AUTH_HEADERS,
        json={"image_base64": jpeg_base64, "embedding": sample_embedding},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["is_match"] is True
    assert body["similarity"] > 0.99


def test_verify_no_match(
    client: TestClient, jpeg_base64: str, other_embedding: list[float]
) -> None:
    resp = client.post(
        "/v1/verify",
        headers=AUTH_HEADERS,
        json={"image_base64": jpeg_base64, "embedding": other_embedding},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_match"] is False


def test_identify_finds_matching_candidate(
    client: TestClient,
    jpeg_base64: str,
    sample_embedding: list[float],
    other_embedding: list[float],
) -> None:
    resp = client.post(
        "/v1/identify",
        headers=AUTH_HEADERS,
        json={
            "image_base64": jpeg_base64,
            "candidates": [
                {"user_id": "user-1", "embedding": other_embedding},
                {"user_id": "user-2", "embedding": sample_embedding},
                {"user_id": "user-3", "embedding": other_embedding},
            ],
            "top_k": 2,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["face_count"] == 1
    assert len(body["matches"]) == 2
    assert body["matches"][0]["user_id"] == "user-2"
    assert body["matches"][0]["is_match"] is True
    assert body["best_match"]["user_id"] == "user-2"


def test_identify_no_match_when_all_below_threshold(
    client: TestClient, jpeg_base64: str, other_embedding: list[float]
) -> None:
    resp = client.post(
        "/v1/identify",
        headers=AUTH_HEADERS,
        json={
            "image_base64": jpeg_base64,
            "candidates": [{"user_id": "u1", "embedding": other_embedding}],
            "top_k": 5,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["best_match"] is None
    assert body["matches"][0]["is_match"] is False


def test_identify_too_many_candidates_returns_413(
    client: TestClient, jpeg_base64: str, sample_embedding: list[float], monkeypatch
) -> None:
    from app.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("MAX_IDENTIFY_CANDIDATES", "2")
    get_settings.cache_clear()

    resp = client.post(
        "/v1/identify",
        headers=AUTH_HEADERS,
        json={
            "image_base64": jpeg_base64,
            "candidates": [
                {"user_id": f"u{i}", "embedding": sample_embedding} for i in range(5)
            ],
            "top_k": 5,
        },
    )
    assert resp.status_code == 413
