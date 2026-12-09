"""InsightFace engine loads only detection and recognition and stays lock-free."""

from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from app.exceptions import ModelNotReadyError
from app.services.face_engine import FaceEngine


class _Recognition:
    def __init__(self, path: Path) -> None:
        self.model_file = str(path)
        self.feat_dim = 512


class _SleepingAnalysis:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = threading.Lock()
        model_file = kwargs.get("_model_file")
        self.models = {"detection": object(), "recognition": _Recognition(Path(model_file))}

    def prepare(self, **kwargs) -> None:
        self.prepare_kwargs = kwargs

    def get(self, image) -> list:
        del image
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(0.05)
            return []
        finally:
            with self._lock:
                self.in_flight -= 1


def _install_fake_insightface(monkeypatch: pytest.MonkeyPatch, analysis_cls: type) -> None:
    package = types.ModuleType("insightface")
    app_module = types.ModuleType("insightface.app")
    app_module.FaceAnalysis = analysis_cls  # type: ignore[attr-defined]
    package.app = app_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "insightface", package)
    monkeypatch.setitem(sys.modules, "insightface.app", app_module)


def test_load_keeps_detection_and_recognition_and_allows_overlap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    weights = tmp_path / "w600k_r50.onnx"
    weights.write_bytes(b"weights-v2")
    created: dict[str, _SleepingAnalysis] = {}

    class _Factory(_SleepingAnalysis):
        def __init__(self, **kwargs) -> None:
            kwargs["_model_file"] = str(weights)
            super().__init__(**kwargs)
            created["app"] = self

    _install_fake_insightface(monkeypatch, _Factory)
    engine = FaceEngine(
        model_name="buffalo_l",
        model_root=tmp_path,
        det_size=(64, 64),
        providers=["CPUExecutionProvider"],
        ctx_id=-1,
        allowed_modules=("detection", "recognition"),
        intra_op_threads=2,
    )
    engine.load()
    assert engine.info is not None
    assert engine.info.model_id == "buffalo_l:w600k_r50"
    assert engine.info.model_version.startswith("insightface-")
    assert engine.info.modules == ("detection", "recognition")
    assert engine.info.embedding_dim == 512
    app = created["app"]
    assert app.kwargs["allowed_modules"] == ["detection", "recognition"]
    assert app.kwargs["providers"] == ["CPUExecutionProvider"]
    assert app.kwargs["sess_options"].intra_op_num_threads == 2
    assert app.prepare_kwargs["det_size"] == (64, 64)

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    app.max_in_flight = 0
    with_threads = [
        threading.Thread(target=engine.analyze, args=(image,)),
        threading.Thread(target=engine.analyze, args=(image,)),
    ]
    for thread in with_threads:
        thread.start()
    for thread in with_threads:
        thread.join()
    assert app.max_in_flight >= 2


def test_analyze_before_load_is_rejected(tmp_path: Path) -> None:
    engine = FaceEngine(
        model_name="buffalo_l",
        model_root=tmp_path,
        det_size=(32, 32),
        providers=["CPUExecutionProvider"],
        ctx_id=-1,
    )
    with pytest.raises(ModelNotReadyError):
        engine.analyze(np.zeros((4, 4, 3), dtype=np.uint8))


def test_missing_requested_module_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class _Partial:
        def __init__(self, **kwargs) -> None:
            del kwargs
            self.models = {"detection": object()}

        def prepare(self, **kwargs) -> None:
            del kwargs

        def get(self, image) -> list:
            del image
            return []

    _install_fake_insightface(monkeypatch, _Partial)
    engine = FaceEngine(
        model_name="buffalo_l",
        model_root=tmp_path,
        det_size=(32, 32),
        providers=["CPUExecutionProvider"],
        ctx_id=-1,
        allowed_modules=("detection", "recognition"),
    )
    with pytest.raises(RuntimeError, match="recognition"):
        engine.load()
