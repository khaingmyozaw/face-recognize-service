"""InsightFace engine and the protocol every backend implements.

``FaceEngineProtocol`` is the swap point. The default ``FaceEngine`` loads
only the detection and recognition modules and does not take a process-wide
lock: ONNX Runtime sessions accept concurrent ``Run`` calls, and request
handlers already hop to a thread pool via ``asyncio.to_thread``.

``ORT_INTRA_OP_THREADS`` (default 1) keeps each session from sizing a thread
pool to the host CPU count, which would oversubscribe a container when several
requests run together.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from app.core.logging import get_logger
from app.exceptions import ModelNotReadyError

logger = get_logger(__name__)

DEFAULT_MODULES = ("detection", "recognition")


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
    model_id: str = ""
    model_version: str = ""
    modules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.model_id:
            self.model_id = self.model_name
        if not self.model_version:
            self.model_version = "0"


class FaceEngineProtocol(Protocol):
    """Implemented by ``FaceEngine`` and by the test double ``FakeFaceEngine``."""

    info: EngineInfo

    def analyze(
        self, image_bgr: np.ndarray, *, with_embedding: bool = True
    ) -> list[FaceRecord]: ...


def build_session_options(intra_op_threads: int):
    """ONNX Runtime options for concurrent requests sharing one session."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(intra_op_threads))
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


class FaceEngine:
    """InsightFace ``FaceAnalysis`` wrapper.

    Instantiate once at startup and keep it on ``app.state.engine``.
    ``analyze`` may run on several threads at once.
    """

    def __init__(
        self,
        *,
        model_name: str,
        model_root: Path,
        det_size: tuple[int, int],
        providers: list[str],
        ctx_id: int,
        allowed_modules: Sequence[str] | None = None,
        intra_op_threads: int = 1,
        model_id: str = "",
        model_version: str = "",
    ) -> None:
        self._model_name = model_name
        self._model_root = model_root
        self._det_size = det_size
        self._providers = providers
        self._ctx_id = ctx_id
        modules = tuple(allowed_modules) if allowed_modules else DEFAULT_MODULES
        if "detection" not in modules:
            raise ValueError("allowed_modules must include detection.")
        self._allowed_modules = modules
        self._intra_op_threads = intra_op_threads
        self._model_id_override = model_id.strip()
        self._model_version_override = model_version.strip()
        self._app = None
        self._embedding_dim: int = 0
        self.info: EngineInfo | None = None

    def load(self) -> None:
        """Load detection + recognition (or the configured module list) and warm up."""
        from insightface.app import FaceAnalysis

        self._model_root.mkdir(parents=True, exist_ok=True)
        session_options = build_session_options(self._intra_op_threads)
        logger.info(
            "Loading InsightFace model=%s modules=%s root=%s providers=%s intra_op_threads=%s",
            self._model_name,
            list(self._allowed_modules),
            self._model_root,
            self._providers,
            self._intra_op_threads,
        )
        app = FaceAnalysis(
            name=self._model_name,
            root=str(self._model_root),
            allowed_modules=list(self._allowed_modules),
            providers=self._providers,
            sess_options=session_options,
        )
        app.prepare(ctx_id=self._ctx_id, det_size=self._det_size)
        missing = [name for name in self._allowed_modules if name not in app.models]
        if missing:
            raise RuntimeError(f"Model pack '{self._model_name}' is missing modules: {missing}.")
        self._app = app
        self._embedding_dim = self._probe_embedding_dim()
        model_id, model_version = self._derive_identity()
        self.info = EngineInfo(
            model_name=self._model_name,
            embedding_dim=self._embedding_dim,
            det_size=self._det_size,
            providers=list(self._providers),
            model_id=self._model_id_override or model_id,
            model_version=self._model_version_override or model_version,
            modules=tuple(self._allowed_modules),
        )
        self._warm_up()
        logger.info(
            "FaceEngine ready model_id=%s model_version=%s embedding_dim=%d",
            self.info.model_id,
            self.info.model_version,
            self._embedding_dim,
        )

    def _derive_identity(self) -> tuple[str, str]:
        """Build a stable id from the recognition filename and a short content hash."""
        path = _recognition_model_path(self._app)
        stem = path.stem if path is not None else "recognition"
        digest = "unknown"
        if path is not None and path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        package_version = _distribution_version("insightface")
        model_id = f"{self._model_name}:{stem}"
        model_version = f"insightface-{package_version}+{digest}"
        return model_id, model_version

    def _probe_embedding_dim(self) -> int:
        """Best-effort probe of the recognition model's output dimensionality."""
        default_dim = 512
        models = getattr(self._app, "models", {}) if self._app else {}
        rec_model = models.get("recognition") if isinstance(models, dict) else None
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
            self._app.get(dummy)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001 - warm-up is best-effort
            logger.warning("Warm-up inference failed (non-fatal): %s", exc)

    def analyze(self, image_bgr: np.ndarray, *, with_embedding: bool = True) -> list[FaceRecord]:
        """Detect faces in a BGR image. Safe to call from multiple threads."""
        if self._app is None:
            raise ModelNotReadyError("Face engine is not initialized.")
        faces = self._app.get(image_bgr)
        return [self._to_record(face, include_embedding=with_embedding) for face in faces]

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


def _recognition_model_path(app) -> Path | None:
    models = getattr(app, "models", {}) if app is not None else {}
    model = models.get("recognition") if isinstance(models, dict) else None
    if model is None:
        return None
    for attr in ("model_file", "model_path", "onnx_file"):
        value = getattr(model, attr, None)
        if isinstance(value, (str, Path)):
            return Path(value)
    session = getattr(model, "session", None)
    for attr in ("_model_path", "model_path"):
        value = getattr(session, attr, None)
        if isinstance(value, (str, Path)):
            return Path(value)
    return None


def _distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "0"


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
