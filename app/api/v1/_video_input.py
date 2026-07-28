"""Helpers for loading a video payload from multipart-form or JSON base64 bodies.

Mirrors ``_image_input.py`` but is video-aware: it preserves the source file
extension so OpenCV can pick the correct demuxer, and enforces the (larger)
video size limit configured in ``Settings.max_video_bytes()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath

from fastapi import Request, UploadFile

from app.exceptions import VideoDecodeError, VideoTooLargeError
from app.services.video_service import decode_video_base64

_DEFAULT_SUFFIX = ".mp4"


@dataclass
class VideoPayload:
    """Raw video bytes plus the extension we should hand to OpenCV."""

    data: bytes
    suffix: str


async def load_video_from_request(
    request: Request,
    *,
    file: UploadFile | None,
    max_bytes: int,
) -> VideoPayload:
    """Return raw video bytes from multipart upload OR JSON ``video_base64``."""
    if file is not None:
        return await _read_upload(file, max_bytes=max_bytes)

    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" not in content_type:
        raise VideoDecodeError(
            "Expected multipart/form-data with 'file' or application/json with 'video_base64'.",
        )

    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise VideoDecodeError(f"Invalid JSON body: {exc}") from exc

    if not isinstance(body, dict) or "video_base64" not in body:
        raise VideoDecodeError("JSON body must contain a 'video_base64' string field.")

    payload = body["video_base64"]
    if not isinstance(payload, str):
        raise VideoDecodeError("'video_base64' must be a string.")

    data = decode_video_base64(payload, max_bytes=max_bytes)
    return VideoPayload(data=data, suffix=_DEFAULT_SUFFIX)


async def _read_upload(file: UploadFile, *, max_bytes: int) -> VideoPayload:
    data = await file.read()
    if len(data) > max_bytes:
        raise VideoTooLargeError(
            "Uploaded video exceeds maximum allowed size.",
            details={"size_bytes": len(data), "max_bytes": max_bytes},
        )
    suffix = _suffix_from_filename(file.filename)
    return VideoPayload(data=data, suffix=suffix)


def _suffix_from_filename(filename: str | None) -> str:
    if not filename:
        return _DEFAULT_SUFFIX
    suffix = PurePosixPath(filename).suffix.lower()
    return suffix or _DEFAULT_SUFFIX
