"""Liveness hook: off, observe, and enforce."""

from __future__ import annotations

import io
import logging

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.config import get_settings
from app.services.face_engine import FaceRecord
from app.services.image_service import decode_image_bytes
from app.services.liveness import PassiveLivenessChecker, StubLivenessChecker
from tests.conftest import AUTH_HEADERS


def test_off_mode_reports_liveness_without_checking(client: TestClient, jpeg_bytes: bytes) -> None:
    resp = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200, resp.text
    liveness = resp.json()["liveness"]
    assert liveness["mode"] == "off"
    assert liveness["live"] is None
    assert liveness["score"] is None
    assert liveness["checker"] is None


def test_enforce_rejects_and_observe_does_not(
    client: TestClient,
    jpeg_bytes: bytes,
    jpeg_base64: str,
    sample_embedding: list[float],
    monkeypatch,
    caplog,
) -> None:
    caplog.set_level(logging.INFO, logger="app.audit")
    stub = StubLivenessChecker(live=False, score=0.2, reason="spoof_suspected")
    client.app.state.liveness_checker_override = stub

    monkeypatch.setenv("LIVENESS_MODE", "enforce")
    get_settings.cache_clear()
    rejected = client.post(
        "/v1/embed",
        headers=AUTH_HEADERS,
        files={"file": ("face.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert rejected.status_code == 422
    error = rejected.json()["error"]
    assert error["code"] == "liveness_failed"
    assert error["details"]["reason"] == "spoof_suspected"
    assert error["details"]["checker"] == "stub"
    assert "image" not in error["details"]

    monkeypatch.setenv("LIVENESS_MODE", "observe")
    get_settings.cache_clear()
    observed = client.post(
        "/v1/verify",
        headers=AUTH_HEADERS,
        json={"image_base64": jpeg_base64, "embedding": sample_embedding},
    )
    assert observed.status_code == 200, observed.text
    body = observed.json()
    assert body["is_match"] is True
    assert body["liveness"]["mode"] == "observe"
    assert body["liveness"]["live"] is False
    assert body["liveness"]["score"] == 0.2
    captured = "\n".join(record.getMessage() for record in caplog.records)
    assert '"event": "liveness_observe"' in captured
    assert "spoof_suspected" in captured
    assert jpeg_base64[:40] not in captured


def test_passive_checker_scores_texture_and_blank_crops(sample_face: FaceRecord) -> None:
    checker = PassiveLivenessChecker(min_score=0.5, reference_blur=80.0)
    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    live, score, reason = checker.assess(blank, sample_face)
    assert live is False
    assert score == 0.0
    assert reason == "low_texture"

    sharp = np.zeros((64, 64, 3), dtype=np.uint8)
    sharp[::2, ::2] = (255, 255, 255)
    sharp[1::2, 1::2] = (0, 0, 0)
    # The fixture bbox starts at (10, 20); keep texture across the whole frame.
    live, score, reason = checker.assess(sharp, sample_face)
    assert live is True
    assert score == 1.0
    assert reason is None


def test_passive_checker_rejects_a_flat_jpeg_crop(sample_face: FaceRecord) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 120, 120)).save(buf, format="JPEG")
    image = decode_image_bytes(buf.getvalue(), max_bytes=1024 * 1024)
    live, score, reason = PassiveLivenessChecker().assess(image, sample_face)
    assert live is False
    assert score < 0.5
    assert reason == "low_texture"
