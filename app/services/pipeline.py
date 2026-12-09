"""Still-image path: embed, quality gate, then the liveness hook."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import Settings
from app.exceptions import QualityRejectedError
from app.schemas.embed import SelectionStrategy
from app.services.face_engine import FaceEngineProtocol, FaceRecord
from app.services.face_service import embedding_from_image
from app.services.liveness import (
    LivenessChecker,
    LivenessResult,
    apply_liveness,
    build_liveness_checker,
)
from app.services.quality import QualityAssessment, evaluate_quality


@dataclass
class StillAssessment:
    face: FaceRecord
    face_count: int
    quality: QualityAssessment
    liveness: LivenessResult


def resolve_liveness_checker(state: object, settings: Settings) -> LivenessChecker:
    """Prefer an explicitly installed checker, otherwise build the configured one."""
    override = getattr(state, "liveness_checker_override", None)
    if override is not None:
        return override
    return build_liveness_checker(
        checker=settings.liveness_checker,
        min_score=settings.liveness_min_score,
        reference_blur=settings.liveness_reference_blur,
    )


def assess_still_image(
    engine: FaceEngineProtocol,
    image_bgr: np.ndarray,
    *,
    settings: Settings,
    checker: LivenessChecker,
    strategy: SelectionStrategy = "largest",
    request_id: str | None = None,
    model_id: str | None = None,
) -> StillAssessment:
    """Detect the primary face and refuse it when quality or liveness says so."""
    face, total = embedding_from_image(
        engine,
        image_bgr,
        min_confidence=settings.min_face_confidence,
        strategy=strategy,
    )
    quality = evaluate_quality(
        image_bgr,
        face,
        face_count=total,
        thresholds=settings.quality_thresholds(),
    )
    if not quality.accepted:
        score = quality.det_score if quality.det_score is not None else quality.blur
        raise QualityRejectedError(
            "Face image failed quality checks.",
            details={"reasons": list(quality.reasons), "metrics": quality.public_dict()},
            score=score,
        )
    liveness = apply_liveness(
        mode=settings.liveness_mode,
        checker=checker,
        image_bgr=image_bgr,
        face=face,
        request_id=request_id,
        model_id=model_id,
    )
    return StillAssessment(face=face, face_count=total, quality=quality, liveness=liveness)
