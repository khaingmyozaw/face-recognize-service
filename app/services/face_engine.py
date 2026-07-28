"""Wrapper around InsightFace's FaceAnalysis providing a stable internal interface."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from app.core.logging import get_logger
from app.exceptions import ModelNotReadyError

logger = get_logger(__name__)


@dataclass
class FaceRecord:
    """Normalized representation of a single detected face."""

    bbox: tuple[float, float, float, float]
    landmarks: list[tuple[float, float]]
    det_score: float
    embedding: list[float] | None = None
    age: int | None = None
    gender: str | None = None
    extras: dict = field(default_factory=dict)


@dataclass
class EngineInfo:
    model_name: str
    embedding_dim: int
    det_size: tuple[int, int]
    providers: list[str]


class FaceEngineProtocol(Protocol):
    """Protocol used by services + tests (FakeFaceEngine) alike."""

    info: EngineInfo

    def analyze(
        self, image_bgr: np.ndarray, *, with_embedding: bool = True
    ) -> list[FaceRecord]: ...


class FaceEngine:
    """Thread-safe wrapper around ``insightface.app.FaceAnalysis``.

    Loading the ONNX models is expensive; instantiate once at startup and keep
    a single instance on ``app.state.engine``.
    """

    def __init__(
        self,
        *,
        model_name: str,
        model_root: Path,
        det_size: tuple[int, int],
        providers: list[str],
        ctx_id: int,
    ) -> None:
        self._model_name = model_name
        self._model_root = model_root
        self._det_size = det_size
        self._providers = providers
        self._ctx_id = ctx_id
        self._lock = threading.Lock()
        self._app = None
        self._embedding_dim: int = 0
        self.info: EngineInfo | None = None  # populated in load()

    def load(self) -> None:
        """Load the ONNX models and run a warm-up inference."""
        from insightface.app import FaceAnalysis

        self._model_root.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Loading InsightFace model=%s root=%s providers=%s",
            self._model_name,
            self._model_root,
            self._providers,
        )
        app = FaceAnalysis(
            name=self._model_name,
            root=str(self._model_root),
            providers=self._providers,
        )
        app.prepare(ctx_id=self._ctx_id, det_size=self._det_size)
        self._app = app

        self._embedding_dim = self._probe_embedding_dim()
        self.info = EngineInfo(
            model_name=self._model_name,
            embedding_dim=self._embedding_dim,
            det_size=self._det_size,
            providers=self._providers,
        )
        self._warm_up()
        logger.info(
            "FaceEngine ready (embedding_dim=%d, det_size=%s)",
            self._embedding_dim,
            self._det_size,
        )

    def _probe_embedding_dim(self) -> int:
        """Best-effort probe of the recognition model's output dimensionality."""
        default_dim = 512
        rec_model = getattr(self._app, "models", {}).get("recognition") if self._app else None
        if rec_model is None:
            return default_dim
        for attr in ("feat_dim", "embedding_size", "output_shape"):
            value = getattr(rec_model, attr, None)
            if isinstance(value, int) and value > 0:
                return value
            if isinstance(value, (list, tuple)) and value and isinstance(value[-1], int):
                return int(value[-1])
        return default_dim

    def _warm_up(self) -> None:
        """Run a dummy inference so the first real request is fast."""
        try:
            dummy = np.zeros((self._det_size[1], self._det_size[0], 3), dtype=np.uint8)
            with self._lock:
                self._app.get(dummy)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001 - warm-up is best-effort
            logger.warning("Warm-up inference failed (non-fatal): %s", exc)

    def analyze(
        self, image_bgr: np.ndarray, *, with_embedding: bool = True
    ) -> list[FaceRecord]:
        """Detect faces in a BGR image and return normalized records."""
        if self._app is None:
            raise ModelNotReadyError("Face engine is not initialized.")
        with self._lock:
            faces = self._app.get(image_bgr)
        return [self._to_record(f, include_embedding=with_embedding) for f in faces]

    @staticmethod
    def _to_record(face, *, include_embedding: bool) -> FaceRecord:
        bbox = tuple(float(v) for v in face.bbox.tolist())
        landmarks_raw = getattr(face, "kps", None)
        landmarks: list[tuple[float, float]] = []
        if landmarks_raw is not None:
            landmarks = [(float(p[0]), float(p[1])) for p in landmarks_raw.tolist()]
        embedding: list[float] | None = None
        if include_embedding:
            emb = getattr(face, "normed_embedding", None)
            if emb is None:
                emb = getattr(face, "embedding", None)
            if emb is not None:
                emb_arr = np.asarray(emb, dtype=np.float32)
                norm = float(np.linalg.norm(emb_arr))
                if norm > 0:
                    emb_arr = emb_arr / norm
                embedding = emb_arr.tolist()
        age = getattr(face, "age", None)
        gender_raw = getattr(face, "sex", None) or getattr(face, "gender", None)
        gender = _normalize_gender(gender_raw)
        return FaceRecord(
            bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
            landmarks=landmarks,
            det_score=float(getattr(face, "det_score", 0.0)),
            embedding=embedding,
            age=int(age) if isinstance(age, (int, float)) else None,
            gender=gender,
        )


def _normalize_gender(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        upper = value.upper()
        if upper in {"M", "MALE"}:
            return "M"
        if upper in {"F", "FEMALE"}:
            return "F"
        return None
    if isinstance(value, (int, float)):
        return "M" if int(value) == 1 else "F"
    return None
