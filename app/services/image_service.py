"""Image decoding and validation.

Accepts uploaded files (multipart) OR raw base64 payloads, validates size and
format, and returns a BGR ``numpy.ndarray`` ready for InsightFace.
"""

from __future__ import annotations

import base64
import binascii
import io

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.exceptions import ImageDecodeError, ImageTooLargeError

_ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}


def decode_image_bytes(data: bytes, *, max_bytes: int) -> np.ndarray:
    """Decode raw image bytes into a BGR numpy array.

    Raises ``ImageTooLargeError`` if the payload exceeds ``max_bytes`` and
    ``ImageDecodeError`` for any other decoding failure.
    """
    if not data:
        raise ImageDecodeError("Image payload is empty.")
    if len(data) > max_bytes:
        raise ImageTooLargeError(
            "Image exceeds maximum allowed size.",
            details={"size_bytes": len(data), "max_bytes": max_bytes},
        )

    try:
        with Image.open(io.BytesIO(data)) as pil_image:
            pil_image.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageDecodeError(f"Unsupported or corrupt image: {exc}") from exc

    try:
        with Image.open(io.BytesIO(data)) as pil_image:
            fmt = (pil_image.format or "").upper()
            if fmt not in _ALLOWED_FORMATS:
                raise ImageDecodeError(
                    f"Unsupported image format '{fmt}'. Allowed: {sorted(_ALLOWED_FORMATS)}.",
                )
            rgb = pil_image.convert("RGB")
            arr = np.array(rgb, dtype=np.uint8)
    except ImageDecodeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ImageDecodeError(f"Failed to decode image: {exc}") from exc

    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def decode_image_base64(payload: str, *, max_bytes: int) -> np.ndarray:
    """Decode a base64-encoded image (optionally prefixed with a data URI)."""
    if not payload:
        raise ImageDecodeError("image_base64 is empty.")

    cleaned = payload.strip()
    if cleaned.startswith("data:"):
        _, _, cleaned = cleaned.partition(",")

    try:
        raw = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageDecodeError(f"Invalid base64 payload: {exc}") from exc

    return decode_image_bytes(raw, max_bytes=max_bytes)
