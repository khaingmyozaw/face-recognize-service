"""Tests for POST /v1/detect."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS, FakeFaceEngine


def test_detect_multipart_returns_faces(
    client: TestClient, jpeg_bytes: bytes
) -> None:
    resp = client.post(
        "/v1/detect",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["face_count"] == 1
    face = body["faces"][0]
    assert face["det_score"] > 0
    assert face["embedding"] is None  # /detect does not include embeddings
    assert face["bbox"]["x1"] < face["bbox"]["x2"]
    assert face["bbox"]["y1"] < face["bbox"]["y2"]


def test_detect_base64_json(client: TestClient, jpeg_base64: str) -> None:
    resp = client.post(
        "/v1/detect",
        headers={**AUTH_HEADERS, "Content-Type": "application/json"},
        json={"image_base64": jpeg_base64},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["face_count"] == 1


def test_detect_returns_zero_when_no_faces(
    client: TestClient, jpeg_bytes: bytes, fake_engine: FakeFaceEngine
) -> None:
    fake_engine.set_faces([])
    resp = client.post(
        "/v1/detect",
        headers=AUTH_HEADERS,
        files={"file": ("empty.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    assert resp.json()["face_count"] == 0


def test_detect_rejects_invalid_image(client: TestClient) -> None:
    resp = client.post(
        "/v1/detect",
        headers=AUTH_HEADERS,
        files={"file": ("bad.jpg", b"not-a-real-image", "image/jpeg")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "image_decode_error"
