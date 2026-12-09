"""Shared pytest fixtures.

We do NOT load real InsightFace models in the test suite. Instead, we patch
``app.main.FaceEngine`` with an in-memory ``FakeFaceEngine`` before the FastAPI
app's lifespan runs.
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

os.environ.setdefault("API_KEY", "test-key-abcdefgh")
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("MATCH_THRESHOLD", "0.40")
os.environ.setdefault("MIN_FACE_CONFIDENCE", "0.5")
os.environ.setdefault("MAX_IMAGE_MB", "10")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app import main  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.services.face_engine import EngineInfo, FaceRecord  # noqa: E402

API_KEY = os.environ["API_KEY"]
AUTH_HEADERS = {"X-API-Key": API_KEY}
EMBEDDING_DIM = 128


class FakeFaceEngine:
    """Test double implementing the FaceEngineProtocol interface."""

    def __init__(self, faces: list[FaceRecord] | None = None, embedding_dim: int = EMBEDDING_DIM):
        self._faces = list(faces or [])
        self._lock = threading.Lock()
        self.analyze_delay_s = 0.0
        self.in_flight = 0
        self.max_in_flight = 0
        self.info = EngineInfo(
            model_name="fake",
            embedding_dim=embedding_dim,
            det_size=(320, 320),
            providers=["FakeProvider"],
            model_id="fake",
            model_version="test",
            modules=("detection", "recognition"),
        )

    def load(self) -> None:
        return None

    def analyze(self, image_bgr: np.ndarray, *, with_embedding: bool = True) -> list[FaceRecord]:
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.analyze_delay_s:
                deadline = time.perf_counter() + 1.0
                while self.in_flight < 2 and time.perf_counter() < deadline:
                    time.sleep(0.01)
                time.sleep(self.analyze_delay_s)
            if not with_embedding:
                return [
                    FaceRecord(
                        bbox=f.bbox,
                        landmarks=list(f.landmarks),
                        det_score=f.det_score,
                        embedding=None,
                        age=f.age,
                        gender=f.gender,
                    )
                    for f in self._faces
                ]
            return [
                FaceRecord(
                    bbox=f.bbox,
                    landmarks=list(f.landmarks),
                    det_score=f.det_score,
                    embedding=list(f.embedding) if f.embedding else None,
                    age=f.age,
                    gender=f.gender,
                )
                for f in self._faces
            ]
        finally:
            with self._lock:
                self.in_flight -= 1

    def set_faces(self, faces: list[FaceRecord]) -> None:
        self._faces = list(faces)


def _rand_unit_vector(seed: int, dim: int = EMBEDDING_DIM) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    v /= float(np.linalg.norm(v))
    return v.tolist()


@pytest.fixture
def sample_embedding() -> list[float]:
    return _rand_unit_vector(seed=42)


@pytest.fixture
def other_embedding() -> list[float]:
    return _rand_unit_vector(seed=99)


@pytest.fixture
def sample_face(sample_embedding: list[float]) -> FaceRecord:
    return FaceRecord(
        bbox=(10.0, 20.0, 110.0, 130.0),
        landmarks=[(30.0, 45.0), (80.0, 45.0), (55.0, 70.0), (35.0, 100.0), (75.0, 100.0)],
        det_score=0.95,
        embedding=sample_embedding,
        age=30,
        gender="M",
    )


@pytest.fixture
def fake_engine(sample_face: FaceRecord) -> FakeFaceEngine:
    return FakeFaceEngine(faces=[sample_face])


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def client(monkeypatch, fake_engine: FakeFaceEngine) -> Iterator[TestClient]:
    """TestClient wired to a fresh FastAPI app with a FakeFaceEngine."""

    def _engine_factory(**_kwargs):
        return fake_engine

    monkeypatch.setattr(main, "FaceEngine", _engine_factory)
    app = main.create_app()
    with TestClient(app) as test_client:
        yield test_client


def patterned_image(width: int = 64, height: int = 64) -> Image.Image:
    """High-contrast image so the default blur/brightness gate accepts it."""
    img = Image.new("RGB", (width, height))
    pixels = img.load()
    assert pixels is not None
    for y in range(height):
        for x in range(width):
            if ((x // 4) + (y // 4)) % 2 == 0:
                pixels[x, y] = (32, 48, 64)
            else:
                pixels[x, y] = (210, 200, 190)
    return img


@pytest.fixture
def jpeg_bytes() -> bytes:
    """A small valid JPEG with texture, so the default quality gate accepts it."""
    buf = io.BytesIO()
    patterned_image().save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@pytest.fixture
def jpeg_base64(jpeg_bytes: bytes) -> str:
    return base64.b64encode(jpeg_bytes).decode("ascii")


def _write_test_video(
    path: Path, *, frame_count: int = 6, width: int = 64, height: int = 64, fps: int = 6
) -> None:
    """Write a small MJPG-encoded AVI. MJPG ships with OpenCV on every platform."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError("Test fixture: cv2.VideoWriter failed to open (missing MJPG codec?).")
    try:
        ys, xs = np.indices((height, width))
        checker = ((xs // 4 + ys // 4) % 2).astype(np.uint8)
        for i in range(frame_count):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[checker == 0] = (32, 48, 64)
            frame[checker == 1] = (210, 200, 190)
            bar = (i * 3) % max(1, width - 2)
            frame[:, bar : bar + 2] = (255, 128, 0)
            writer.write(frame)
    finally:
        writer.release()


@pytest.fixture
def video_bytes(tmp_path: Path) -> bytes:
    """A small deterministic MJPG-encoded video with 6 frames at 6 fps."""
    video_path = tmp_path / "sample.avi"
    _write_test_video(video_path)
    return video_path.read_bytes()


@pytest.fixture
def video_base64(video_bytes: bytes) -> str:
    return base64.b64encode(video_bytes).decode("ascii")


@pytest.fixture
def tiny_video_path() -> Iterator[Path]:
    """Persisted temp video path for tests that need a file on disk."""
    fd, name = tempfile.mkstemp(suffix=".avi", prefix="facerec_test_")
    os.close(fd)
    path = Path(name)
    try:
        _write_test_video(path)
        yield path
    finally:
        path.unlink(missing_ok=True)
