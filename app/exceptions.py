"""Custom exceptions raised by the service layer."""

from __future__ import annotations


class ServiceError(Exception):
    """Base class for service-layer errors that map to HTTP responses."""

    code: str = "service_error"
    http_status: int = 500

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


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
