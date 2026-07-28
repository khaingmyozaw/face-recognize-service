"""Shared pytest fixtures.

We do NOT load real InsightFace models in the test suite. Instead, we patch
``app.main.FaceEngine`` with an in-memory ``FakeFaceEngine`` before the FastAPI
app's lifespan runs.
"""

from __future__ import annotations

import base64
import io
import os
from collections.abc import Iterator

os.environ.setdefault("API_KEY", "test-key-abcdefgh")
os.environ.setdefault("LOG_LEVEL", "WARNING")
os.environ.setdefault("MATCH_THRESHOLD", "0.40")
os.environ.setdefault("MIN_FACE_CONFIDENCE", "0.5")
os.environ.setdefault("MAX_IMAGE_MB", "10")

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
        self.info = EngineInfo(
            model_name="fake",
            embedding_dim=embedding_dim,
            det_size=(320, 320),
            providers=["FakeProvider"],
        )

    def load(self) -> None:
        return None

    def analyze(
        self, image_bgr: np.ndarray, *, with_embedding: bool = True
    ) -> list[FaceRecord]:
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


@pytest.fixture
def jpeg_bytes() -> bytes:
    """A small valid JPEG (grayscale gradient) for upload tests."""
    img = Image.new("RGB", (64, 64), color=(100, 120, 140))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@pytest.fixture
def jpeg_base64(jpeg_bytes: bytes) -> str:
    return base64.b64encode(jpeg_bytes).decode("ascii")
