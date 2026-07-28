"""Tests for POST /v1/video/enroll and POST /v1/video/identify."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS, EMBEDDING_DIM, FakeFaceEngine


def test_video_enroll_multipart_returns_aggregated_embedding(
    client: TestClient, video_bytes: bytes
) -> None:
    resp = client.post(
        "/v1/video/enroll",
        headers=AUTH_HEADERS,
        files={"file": ("sample.avi", video_bytes, "video/x-msvideo")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["embedding_dim"] == EMBEDDING_DIM
    assert len(body["embedding"]) == EMBEDDING_DIM
    assert body["frames_sampled"] >= 1
    assert body["frames_with_face"] >= 1
    assert body["frames_with_face"] <= body["frames_sampled"]
    assert 0.0 <= body["avg_det_score"] <= 1.0
    assert body["source_frame_count"] >= 1


def test_video_enroll_base64_json(client: TestClient, video_base64: str) -> None:
    resp = client.post(
        "/v1/video/enroll",
        headers=AUTH_HEADERS,
        json={"video_base64": video_base64, "sample_fps": 6, "max_frames": 4},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["frames_sampled"] <= 4


def test_video_enroll_no_face_returns_422(
    client: TestClient, video_bytes: bytes, fake_engine: FakeFaceEngine
) -> None:
    fake_engine.set_faces([])
    resp = client.post(
        "/v1/video/enroll",
        headers=AUTH_HEADERS,
        files={"file": ("sample.avi", video_bytes, "video/x-msvideo")},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "no_faces_in_video"


def test_video_enroll_bad_video_returns_400(client: TestClient) -> None:
    resp = client.post(
        "/v1/video/enroll",
        headers=AUTH_HEADERS,
        files={"file": ("junk.mp4", b"not-a-real-video", "video/mp4")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "video_decode_error"


def test_video_enroll_missing_body_returns_400(client: TestClient) -> None:
    resp = client.post("/v1/video/enroll", headers=AUTH_HEADERS)
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "video_decode_error"


def test_video_identify_matches_candidate(
    client: TestClient,
    video_base64: str,
    sample_embedding: list[float],
    other_embedding: list[float],
) -> None:
    resp = client.post(
        "/v1/video/identify",
        headers=AUTH_HEADERS,
        json={
            "video_base64": video_base64,
            "candidates": [
                {"user_id": "user-a", "embedding": other_embedding},
                {"user_id": "user-b", "embedding": sample_embedding},
            ],
            "top_k": 2,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["frames_with_face"] >= 1
    assert body["matches"][0]["user_id"] == "user-b"
    assert body["matches"][0]["is_match"] is True
    assert body["best_match"]["user_id"] == "user-b"


def test_video_identify_no_match_when_below_threshold(
    client: TestClient, video_base64: str, other_embedding: list[float]
) -> None:
    resp = client.post(
        "/v1/video/identify",
        headers=AUTH_HEADERS,
        json={
            "video_base64": video_base64,
            "candidates": [{"user_id": "u1", "embedding": other_embedding}],
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["best_match"] is None
    assert body["matches"][0]["is_match"] is False


def test_video_identify_too_many_candidates_returns_413(
    client: TestClient,
    video_base64: str,
    sample_embedding: list[float],
    monkeypatch,
) -> None:
    from app.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("MAX_IDENTIFY_CANDIDATES", "2")
    get_settings.cache_clear()

    resp = client.post(
        "/v1/video/identify",
        headers=AUTH_HEADERS,
        json={
            "video_base64": video_base64,
            "candidates": [
                {"user_id": f"u{i}", "embedding": sample_embedding} for i in range(5)
            ],
        },
    )
    assert resp.status_code == 413


def test_video_identify_requires_api_key(client: TestClient, video_base64: str) -> None:
    resp = client.post(
        "/v1/video/identify",
        json={
            "video_base64": video_base64,
            "candidates": [{"user_id": "u1", "embedding": [0.1, 0.2]}],
        },
    )
    assert resp.status_code == 401


def test_info_includes_video_config(client: TestClient) -> None:
    resp = client.get("/v1/info", headers=AUTH_HEADERS)
    assert resp.status_code == 200
    body = resp.json()
    assert "video" in body
    assert set(body["video"]).issuperset(
        {"max_video_mb", "sample_fps", "max_frames", "min_frames_with_face"}
    )
