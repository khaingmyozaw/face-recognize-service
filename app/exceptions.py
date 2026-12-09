"""Custom exceptions raised by the service layer."""

from __future__ import annotations


class ServiceError(Exception):
    """Base class for service-layer errors that map to HTTP responses."""

    code: str = "service_error"
    http_status: int = 500

    def __init__(
        self,
        message: str,
        *,
        details: dict | None = None,
        headers: dict[str, str] | None = None,
        score: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}
        self.headers = headers
        self.score = score


class ImageDecodeError(ServiceError):
    code = "image_decode_error"
    http_status = 400


class ImageTooLargeError(ServiceError):
    code = "image_too_large"
    http_status = 413


class NoFaceDetectedError(ServiceError):
    code = "no_face_detected"
    http_status = 422


class MultipleFacesError(ServiceError):
    code = "multiple_faces"
    http_status = 422


class InvalidEmbeddingError(ServiceError):
    code = "invalid_embedding"
    http_status = 400


class ModelNotReadyError(ServiceError):
    code = "model_not_ready"
    http_status = 503


class ModelMismatchError(ServiceError):
    """Raised when callers try to mix embeddings from different models."""

    code = "model_mismatch"
    http_status = 400


class QualityRejectedError(ServiceError):
    """Raised when a face fails the configurable quality gate."""

    code = "quality_rejected"
    http_status = 422


class LivenessFailedError(ServiceError):
    """Raised when liveness mode is ``enforce`` and the face is not live."""

    code = "liveness_failed"
    http_status = 422


class RateLimitedError(ServiceError):
    """Raised when an in-process rate limit is exceeded."""

    code = "rate_limited"
    http_status = 429

    def __init__(self, retry_after: int) -> None:
        seconds = max(1, int(retry_after))
        super().__init__(
            "Rate limit exceeded.",
            details={"retry_after": seconds},
            headers={"Retry-After": str(seconds)},
            score=None,
        )
        self.retry_after = seconds


class NotImplementedYetError(ServiceError):
    code = "not_implemented"
    http_status = 501


class VideoDecodeError(ServiceError):
    code = "video_decode_error"
    http_status = 400


class VideoTooLargeError(ServiceError):
    code = "video_too_large"
    http_status = 413


class NoFacesInVideoError(ServiceError):
    """Raised when no frame in a video contains a detectable face."""

    code = "no_faces_in_video"
    http_status = 422
