"""Orchestration of face detection + embedding on top of the FaceEngine."""

from __future__ import annotations

import numpy as np

from app.exceptions import (
    InvalidEmbeddingError,
    NoFaceDetectedError,
)
from app.schemas.common import BoundingBox, FaceRecordOut
from app.schemas.embed import SelectionStrategy
from app.services.face_engine import FaceEngineProtocol, FaceRecord


def detect_faces(
    engine: FaceEngineProtocol,
    image_bgr: np.ndarray,
    *,
    min_confidence: float,
    with_embedding: bool = False,
) -> list[FaceRecord]:
    """Detect all faces above ``min_confidence`` in the image."""
    faces = engine.analyze(image_bgr, with_embedding=with_embedding)
    return [f for f in faces if f.det_score >= min_confidence]


def select_primary_face(
    faces: list[FaceRecord],
    *,
    strategy: SelectionStrategy = "largest",
) -> FaceRecord:
    """Pick a single face from a list according to the given strategy."""
    if not faces:
        raise NoFaceDetectedError("No face detected in the image.")
    if strategy == "highest_score":
        return max(faces, key=lambda f: f.det_score)
    return max(faces, key=_bbox_area)


def _bbox_area(face: FaceRecord) -> float:
    x1, y1, x2, y2 = face.bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def to_face_record_out(face: FaceRecord, *, include_embedding: bool = False) -> FaceRecordOut:
    x1, y1, x2, y2 = face.bbox
    return FaceRecordOut(
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
        landmarks=list(face.landmarks),
        det_score=face.det_score,
        age=face.age,
        gender=face.gender,
        embedding=list(face.embedding) if (include_embedding and face.embedding) else None,
    )


def embedding_from_image(
    engine: FaceEngineProtocol,
    image_bgr: np.ndarray,
    *,
    min_confidence: float,
    strategy: SelectionStrategy = "largest",
) -> tuple[FaceRecord, int]:
    """Detect faces, pick the primary one, and ensure it has an embedding.

    Returns the selected FaceRecord and the total face count (post-filter).
    """
    faces = detect_faces(
        engine, image_bgr, min_confidence=min_confidence, with_embedding=True
    )
    face = select_primary_face(faces, strategy=strategy)
    if not face.embedding:
        raise InvalidEmbeddingError("Recognition model did not return an embedding.")
    return face, len(faces)
