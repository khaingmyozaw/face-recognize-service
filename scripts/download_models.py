"""Pre-fetch InsightFace models so runtime containers don't need network access.

Called at Docker build time (see Dockerfile) and available as a Make target
(`make download-models`) for local development.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    model_name = os.environ.get("MODEL_NAME", "buffalo_l")
    model_root = Path(os.environ.get("MODEL_ROOT", "./models")).resolve()
    det_w, det_h = _parse_det_size(os.environ.get("DET_SIZE", "640,640"))

    model_root.mkdir(parents=True, exist_ok=True)
    print(f"[download_models] Downloading '{model_name}' into {model_root}")

    try:
        from insightface.app import FaceAnalysis
    except ImportError as exc:
        print(f"[download_models] insightface is not installed: {exc}", file=sys.stderr)
        return 1

    modules = [
        part.strip()
        for part in os.environ.get("MODEL_MODULES", "detection,recognition").split(",")
        if part.strip()
    ]
    try:
        app = FaceAnalysis(
            name=model_name,
            root=str(model_root),
            allowed_modules=modules,
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1, det_size=(det_w, det_h))
    except Exception as exc:  # noqa: BLE001
        print(f"[download_models] Failed to prepare model: {exc}", file=sys.stderr)
        return 2

    print("[download_models] Model ready.")
    return 0


def _parse_det_size(value: str) -> tuple[int, int]:
    parts = value.split(",")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        return (640, 640)
    return int(parts[0]), int(parts[1])


if __name__ == "__main__":
    raise SystemExit(main())
