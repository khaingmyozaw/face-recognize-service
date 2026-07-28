"""Tests for POST /v1/compare and /v1/compare/images."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS, EMBEDDING_DIM


def test_compare_identical_embeddings_is_match(
    client: TestClient, sample_embedding: list[float]
) -> None:
    resp = client.post(
        "/v1/compare",
        headers=AUTH_HEADERS,
        json={"embedding_a": sample_embedding, "embedding_b": sample_embedding},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["similarity"] > 0.99
    assert body["is_match"] is True


def test_compare_orthogonal_embeddings_no_match(client: TestClient) -> None:
    dim = EMBEDDING_DIM
    a = np.zeros(dim)
    a[0] = 1.0
    b = np.zeros(dim)
    b[1] = 1.0
    resp = client.post(
        "/v1/compare",
        headers=AUTH_HEADERS,
        json={"embedding_a": a.tolist(), "embedding_b": b.tolist()},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert abs(body["similarity"]) < 1e-6
    assert body["is_match"] is False


def test_compare_dim_mismatch_returns_422(client: TestClient) -> None:
    resp = client.post(
        "/v1/compare",
        headers=AUTH_HEADERS,
        json={"embedding_a": [1.0, 0.0, 0.0], "embedding_b": [1.0, 0.0]},
    )
    assert resp.status_code == 422


def test_compare_threshold_override(
    client: TestClient, sample_embedding: list[float], other_embedding: list[float]
) -> None:
    resp = client.post(
        "/v1/compare",
        headers=AUTH_HEADERS,
        json={
            "embedding_a": sample_embedding,
            "embedding_b": other_embedding,
            "threshold": -1.0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["threshold"] == -1.0
    assert body["is_match"] is True


def test_compare_images(client: TestClient, jpeg_base64: str) -> None:
    resp = client.post(
        "/v1/compare/images",
        headers=AUTH_HEADERS,
        json={"image_a_base64": jpeg_base64, "image_b_base64": jpeg_base64},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["similarity"] > 0.99
    assert body["is_match"] is True
