"""Quality gate: reason codes and the default thresholds."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
from PIL import Image

from app.config import get_settings
from app.services.face_engine import FaceRecord
from app.services.image_service import decode_image_bytes
from app.services.quality import evaluate_quality
from tests.conftest import AUTH_HEADERS, patterned_image


def _solid_jpeg(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_default_thresholds_accept_the_fixture_face(
    jpeg_bytes: bytes, sample_face: FaceRecord
) -> None:
    image = decode_image_bytes(jpeg_bytes, max_bytes=1024 * 1024)
    assessment = evaluate_quality(
        image,
        sample_face,
        face_count=1,
        thresholds=get_settings().quality_thresholds(),
    )
    assert assessment.accepted, assessment


def test_blank_image_is_rejected_for_blur_and_darkness(
    client: TestClient, sample_face: FaceRecord
) -> None:
    resp = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("blank.jpg", _solid_jpeg((0, 0, 0)), "image/jpeg")},
    )
    assert resp.status_code == 422, resp.text
    body = resp.json()["error"]
    assert body["code"] == "quality_rejected"
    reasons = body["details"]["reasons"]
    assert "too_blurry" in reasons
    assert "too_dark" in reasons
    assert sample_face.embedding is not None
    assert str(sample_face.embedding[0]) not in resp.text


def test_white_image_is_too_bright(client: TestClient) -> None:
    resp = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("white.jpg", _solid_jpeg((255, 255, 255)), "image/jpeg")},
    )
    assert resp.status_code == 422
    reasons = resp.json()["error"]["details"]["reasons"]
    assert "too_bright" in reasons


def test_small_face_is_rejected(
    client: TestClient, jpeg_bytes: bytes, sample_face: FaceRecord, fake_engine
) -> None:
    fake_engine.set_faces(
        [
            FaceRecord(
                bbox=(8.0, 8.0, 24.0, 24.0),
                landmarks=list(sample_face.landmarks),
                det_score=sample_face.det_score,
                embedding=list(sample_face.embedding or []),
            )
        ]
    )
    resp = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 422
    assert "face_too_small" in resp.json()["error"]["details"]["reasons"]


def test_extreme_roll_is_rejected(
    client: TestClient, jpeg_bytes: bytes, sample_face: FaceRecord, fake_engine
) -> None:
    rolled = [
        (10.0, 20.0),
        (40.0, 70.0),
        (30.0, 50.0),
        (20.0, 80.0),
        (50.0, 90.0),
    ]
    fake_engine.set_faces(
        [
            FaceRecord(
                bbox=sample_face.bbox,
                landmarks=rolled,
                det_score=sample_face.det_score,
                embedding=list(sample_face.embedding or []),
            )
        ]
    )
    resp = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 422, resp.text
    assert "roll_too_high" in resp.json()["error"]["details"]["reasons"]


def test_too_many_faces_when_configured(
    client: TestClient, jpeg_bytes: bytes, sample_face: FaceRecord, fake_engine, monkeypatch
) -> None:
    monkeypatch.setenv("QUALITY_MAX_FACES", "1")
    get_settings.cache_clear()
    fake_engine.set_faces([sample_face, sample_face])
    resp = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 422
    assert "too_many_faces" in resp.json()["error"]["details"]["reasons"]


def test_low_detection_score_is_rejected(
    client: TestClient, jpeg_bytes: bytes, sample_face: FaceRecord, fake_engine, monkeypatch
) -> None:
    monkeypatch.setenv("QUALITY_MIN_DET_SCORE", "0.99")
    get_settings.cache_clear()
    fake_engine.set_faces(
        [
            FaceRecord(
                bbox=sample_face.bbox,
                landmarks=list(sample_face.landmarks),
                det_score=0.6,
                embedding=list(sample_face.embedding or []),
            )
        ]
    )
    resp = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 422
    assert "low_det_score" in resp.json()["error"]["details"]["reasons"]


def test_face_outside_the_frame_is_rejected(
    client: TestClient, jpeg_bytes: bytes, sample_face: FaceRecord, fake_engine
) -> None:
    fake_engine.set_faces(
        [
            FaceRecord(
                bbox=(400.0, 400.0, 500.0, 520.0),
                landmarks=list(sample_face.landmarks),
                det_score=sample_face.det_score,
                embedding=list(sample_face.embedding or []),
            )
        ]
    )
    resp = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 422
    assert "face_out_of_frame" in resp.json()["error"]["details"]["reasons"]


def test_patterned_image_helper_is_not_a_flat_color() -> None:
    image = patterned_image()
    colors = {image.getpixel((0, 0)), image.getpixel((4, 0))}
    assert len(colors) == 2
