"""Orchestration of face detection + embedding on top of the FaceEngine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.exceptions import (
    InvalidEmbeddingError,
    NoFaceDetectedError,
)
from app.schemas.common import BoundingBox, FaceRecordOut
from app.schemas.embed import SelectionStrategy
from app.services.face_engine import FaceEngineProtocol, FaceRecord
from app.services.quality import QualityAssessment, QualityThresholds, evaluate_quality


@dataclass
class FrameEmbedding:
    """Result of running the face pipeline on a single frame."""

    frame_index: int
    face: FaceRecord | None
    face_count: int
    quality: QualityAssessment | None = None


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
    faces = detect_faces(engine, image_bgr, min_confidence=min_confidence, with_embedding=True)
    face = select_primary_face(faces, strategy=strategy)
    if not face.embedding:
        raise InvalidEmbeddingError("Recognition model did not return an embedding.")
    return face, len(faces)


def embed_frames(
    engine: FaceEngineProtocol,
    frames: Sequence[np.ndarray],
    frame_indices: Sequence[int],
    *,
    min_confidence: float,
    strategy: SelectionStrategy = "largest",
    quality: QualityThresholds | None = None,
) -> list[FrameEmbedding]:
    """Run detection+embedding on each frame; missing faces are recorded (not raised).

    Frames that fail the quality gate are kept in the result with ``face=None``
    and the assessment attached, so the caller can explain the rejection.
    """
    if len(frames) != len(frame_indices):
        raise ValueError("frames and frame_indices must be the same length.")

    results: list[FrameEmbedding] = []
    for idx, frame in zip(frame_indices, frames, strict=True):
        faces = detect_faces(engine, frame, min_confidence=min_confidence, with_embedding=True)
        if not faces:
            results.append(FrameEmbedding(frame_index=idx, face=None, face_count=0))
            continue
        primary = select_primary_face(faces, strategy=strategy)
        assessment = None
        if quality is not None:
            assessment = evaluate_quality(frame, primary, face_count=len(faces), thresholds=quality)
            if not assessment.accepted:
                results.append(
                    FrameEmbedding(
                        frame_index=idx,
                        face=None,
                        face_count=len(faces),
                        quality=assessment,
                    )
                )
                continue
        face = primary if primary.embedding else None
        results.append(
            FrameEmbedding(
                frame_index=idx,
                face=face,
                face_count=len(faces),
                quality=assessment,
            )
        )
    return results


def aggregate_embeddings(embeddings: Sequence[Sequence[float]]) -> list[float]:
    """Return the L2-normalized mean of a list of L2-normalized embeddings.

    Averaging unit vectors and re-normalizing yields a robust identity vector
    for a person seen across multiple frames.
    """
    if not embeddings:
        raise InvalidEmbeddingError("Cannot aggregate an empty list of embeddings.")

    stacked = np.stack([np.asarray(vec, dtype=np.float32) for vec in embeddings], axis=0)
    if not np.isfinite(stacked).all():
        raise InvalidEmbeddingError("Frame embeddings contain non-finite values.")

    mean = stacked.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm == 0.0:
        raise InvalidEmbeddingError("Aggregated embedding has zero norm.")
    return (mean / norm).astype(np.float32).tolist()
