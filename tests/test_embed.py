"""Tests for POST /v1/embed."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS, EMBEDDING_DIM, FakeFaceEngine


def test_embed_returns_vector_of_expected_dim(
    client: TestClient, jpeg_bytes: bytes
) -> None:
    resp = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["embedding_dim"] == EMBEDDING_DIM
    assert len(body["embedding"]) == EMBEDDING_DIM
    assert 0.0 <= body["det_score"] <= 1.0
    assert body["selected_strategy"] == "largest"


def test_embed_no_face_returns_422(
    client: TestClient, jpeg_bytes: bytes, fake_engine: FakeFaceEngine
) -> None:
    fake_engine.set_faces([])
    resp = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("empty.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "no_face_detected"


def test_embed_strategy_highest_score(
    client: TestClient, jpeg_bytes: bytes
) -> None:
    resp = client.post(
        "/v1/embed?strategy=highest_score",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    assert resp.json()["selected_strategy"] == "highest_score"
