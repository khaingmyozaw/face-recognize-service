"""Helpers for loading an image from either multipart-form or JSON base64 bodies."""

from __future__ import annotations

import numpy as np
from fastapi import Request, UploadFile

from app.exceptions import ImageDecodeError, ImageTooLargeError
from app.services.image_service import decode_image_base64, decode_image_bytes


async def load_image_from_request(
    request: Request,
    *,
    file: UploadFile | None,
    max_bytes: int,
) -> np.ndarray:
    """Return a BGR numpy image from a multipart upload OR JSON base64 payload.

    Precedence: if ``file`` is provided (multipart), use it; otherwise parse
    JSON body and expect ``image_base64``.
    """
    if file is not None:
        return await _read_upload(file, max_bytes=max_bytes)

    content_type = (request.headers.get("content-type") or "").lower()
    if "application/json" not in content_type:
        raise ImageDecodeError(
            "Expected multipart/form-data with 'file' or application/json with 'image_base64'.",
        )

    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise ImageDecodeError(f"Invalid JSON body: {exc}") from exc

    if not isinstance(body, dict) or "image_base64" not in body:
        raise ImageDecodeError("JSON body must contain an 'image_base64' string field.")

    payload = body["image_base64"]
    if not isinstance(payload, str):
        raise ImageDecodeError("'image_base64' must be a string.")

    return decode_image_base64(payload, max_bytes=max_bytes)


async def _read_upload(file: UploadFile, *, max_bytes: int) -> np.ndarray:
    data = await file.read()
    if len(data) > max_bytes:
        raise ImageTooLargeError(
            "Uploaded file exceeds maximum allowed size.",
            details={"size_bytes": len(data), "max_bytes": max_bytes},
        )
    return decode_image_bytes(data, max_bytes=max_bytes)
