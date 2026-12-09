"""Model identity is returned with embeddings and blocks mixed-model compares."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS


def test_embed_and_health_carry_model_identity(client: TestClient, jpeg_bytes: bytes) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_id"] == "fake"
    assert health.json()["model_version"] == "test"

    embedded = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert embedded.status_code == 200, embedded.text
    body = embedded.json()
    assert body["model_id"] == "fake"
    assert body["model_version"] == "test"
    assert body["quality"]["accepted"] is True

    info = client.get("/v1/info", headers=AUTH_HEADERS)
    assert info.status_code == 200
    payload = info.json()
    assert payload["model_id"] == "fake"
    assert payload["liveness_mode"] == "off"
    assert payload["modules"] == ["detection", "recognition"]
    assert "min_blur" in payload["quality"]
    assert "per_key" in payload["rate_limit"]


def test_verify_rejects_a_different_model_id(
    client: TestClient, jpeg_base64: str, sample_embedding: list[float]
) -> None:
    response = client.post(
        "/v1/verify",
        headers=AUTH_HEADERS,
        json={
            "image_base64": jpeg_base64,
            "embedding": sample_embedding,
            "model_id": "buffalo_l:other",
        },
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "model_mismatch"
    assert error["details"]["active_model_id"] == "fake"
    assert "buffalo_l:other" in error["details"]["rejected_model_ids"]


def test_compare_rejects_vectors_from_different_models(
    client: TestClient, sample_embedding: list[float]
) -> None:
    response = client.post(
        "/v1/compare",
        headers=AUTH_HEADERS,
        json={
            "embedding_a": sample_embedding,
            "embedding_b": sample_embedding,
            "model_id_a": "buffalo_l:w600k_r50",
            "model_id_b": "buffalo_s:w600k_mbf",
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "model_mismatch"


def test_compare_echoes_a_shared_model_id(
    client: TestClient, sample_embedding: list[float]
) -> None:
    response = client.post(
        "/v1/compare",
        headers=AUTH_HEADERS,
        json={
            "embedding_a": sample_embedding,
            "embedding_b": sample_embedding,
            "model_id_a": "buffalo_l:w600k_r50",
            "model_id_b": "buffalo_l:w600k_r50",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["model_id"] == "buffalo_l:w600k_r50"
    assert response.json()["is_match"] is True


def test_identify_rejects_a_candidate_from_another_model(
    client: TestClient, jpeg_base64: str, sample_embedding: list[float]
) -> None:
    response = client.post(
        "/v1/identify",
        headers=AUTH_HEADERS,
        json={
            "image_base64": jpeg_base64,
            "candidates": [
                {"user_id": "user-1", "embedding": sample_embedding, "model_id": "other"}
            ],
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "model_mismatch"
