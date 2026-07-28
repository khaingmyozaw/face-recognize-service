"""Video decoding and frame sampling utilities.

OpenCV requires a file path to open a video, so we buffer the incoming bytes
to a temporary file, extract a bounded set of frames, and immediately clean up.
Frames are returned as BGR numpy arrays — the exact format the FaceEngine
expects — so downstream services do not need to know a video was involved.
"""

from __future__ import annotations

import base64
import binascii
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.exceptions import VideoDecodeError, VideoTooLargeError

_ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


@dataclass
class VideoFrames:
    """Result of sampling frames from a decoded video."""

    frames: list[np.ndarray]
    source_fps: float
    source_frame_count: int
    sampled_indices: list[int]


def decode_video_base64(payload: str, *, max_bytes: int) -> bytes:
    """Decode a base64-encoded video payload (optionally with a data URI prefix)."""
    if not payload:
        raise VideoDecodeError("video_base64 is empty.")

    cleaned = payload.strip()
    if cleaned.startswith("data:"):
        _, _, cleaned = cleaned.partition(",")

    try:
        raw = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise VideoDecodeError(f"Invalid base64 payload: {exc}") from exc

    if not raw:
        raise VideoDecodeError("Decoded video payload is empty.")
    if len(raw) > max_bytes:
        raise VideoTooLargeError(
            "Video exceeds maximum allowed size.",
            details={"size_bytes": len(raw), "max_bytes": max_bytes},
        )
    return raw


def extract_frames(
    data: bytes,
    *,
    max_bytes: int,
    sample_fps: float,
    max_frames: int,
    suffix: str = ".mp4",
) -> VideoFrames:
    """Buffer ``data`` to a temp file and return a bounded set of sampled frames."""
    if not data:
        raise VideoDecodeError("Video payload is empty.")
    if len(data) > max_bytes:
        raise VideoTooLargeError(
            "Video exceeds maximum allowed size.",
            details={"size_bytes": len(data), "max_bytes": max_bytes},
        )

    normalized_suffix = _normalize_suffix(suffix)
    tmp_path = _write_temp_video(data, suffix=normalized_suffix)
    try:
        return _sample_frames(tmp_path, sample_fps=sample_fps, max_frames=max_frames)
    finally:
        _safe_unlink(tmp_path)


def _normalize_suffix(suffix: str) -> str:
    ext = (suffix or "").lower()
    if not ext.startswith("."):
        ext = f".{ext}" if ext else ".mp4"
    if ext not in _ALLOWED_EXTENSIONS:
        raise VideoDecodeError(
            f"Unsupported video extension '{ext}'. Allowed: {sorted(_ALLOWED_EXTENSIONS)}.",
        )
    return ext


def _write_temp_video(data: bytes, *, suffix: str) -> Path:
    fd, name = tempfile.mkstemp(suffix=suffix, prefix="facerec_video_")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    except OSError as exc:
        _safe_unlink(Path(name))
        raise VideoDecodeError(f"Failed to buffer video: {exc}") from exc
    return Path(name)


def _sample_frames(
    path: Path, *, sample_fps: float, max_frames: int
) -> VideoFrames:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoDecodeError("Could not open video (unsupported codec or corrupt file).")

    try:
        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = _compute_frame_step(source_fps=source_fps, sample_fps=sample_fps)
        frames, indices = _read_every_nth_frame(cap, step=step, max_frames=max_frames)
    finally:
        cap.release()

    if not frames:
        raise VideoDecodeError("Video contained no decodable frames.")

    return VideoFrames(
        frames=frames,
        source_fps=source_fps,
        source_frame_count=source_frame_count,
        sampled_indices=indices,
    )


def _compute_frame_step(*, source_fps: float, sample_fps: float) -> int:
    """Return the frame stride that approximates ``sample_fps`` on this source."""
    if source_fps <= 0 or sample_fps <= 0:
        return 1
    step = int(round(source_fps / sample_fps))
    return max(1, step)


def _read_every_nth_frame(
    cap: cv2.VideoCapture, *, step: int, max_frames: int
) -> tuple[list[np.ndarray], list[int]]:
    frames: list[np.ndarray] = []
    indices: list[int] = []
    idx = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx % step == 0:
            frames.append(frame)
            indices.append(idx)
        idx += 1
    return frames, indices


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        # Best-effort cleanup; a leaked temp file must not fail the request.
        pass
