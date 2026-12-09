"""Liveness hook.

Modes:
- ``off`` — the checker is not called and the face is never rejected.
- ``observe`` — the checker runs and a failure is logged, but the request continues.
- ``enforce`` — a failure rejects the request with ``liveness_failed``.

``PassiveLivenessChecker`` is a texture heuristic, not a certified
presentation-attack detector. Replace it by implementing ``LivenessChecker``
and assigning the instance to ``app.state.liveness_checker_override``, or by
extending ``build_liveness_checker``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from app.core.audit import log_liveness_observation
from app.exceptions import LivenessFailedError
from app.services.face_engine import FaceRecord
from app.services.quality import crop_face


@dataclass(frozen=True)
class LivenessResult:
    mode: str
    live: bool | None
    score: float | None
    reason: str | None
    checker: str | None

    def public_dict(self) -> dict[str, object]:
        score = None if self.score is None else round(float(self.score), 6)
        return {
            "mode": self.mode,
            "live": self.live,
            "score": score,
            "reason": self.reason,
            "checker": self.checker,
        }


class LivenessChecker(Protocol):
    """Pluggable passive (or active) liveness implementation."""

    name: str

    def assess(self, image_bgr: np.ndarray, face: FaceRecord) -> tuple[bool, float, str | None]:
        """Return ``(is_live, score_0_to_1, reason_if_not_live)``."""


class PassiveLivenessChecker:
    """Score high-frequency energy in the face crop.

    Flat crops (blank frames, heavy blur, some printed copies) score low.
    This is a hook so a real anti-spoof model can be swapped in later.
    """

    name = "passive"

    def __init__(self, *, min_score: float = 0.5, reference_blur: float = 80.0) -> None:
        if reference_blur <= 0:
            raise ValueError("reference_blur must be > 0")
        self._min_score = float(min_score)
        self._reference_blur = float(reference_blur)

    def assess(self, image_bgr: np.ndarray, face: FaceRecord) -> tuple[bool, float, str | None]:
        crop = crop_face(image_bgr, face.bbox)
        if crop.size == 0 or crop.shape[0] < 3 or crop.shape[1] < 3:
            return False, 0.0, "no_face_crop"
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if not np.isfinite(blur):
            blur = 0.0
        score = float(np.clip(blur / self._reference_blur, 0.0, 1.0))
        live = score >= self._min_score
        return live, score, None if live else "low_texture"


class StubLivenessChecker:
    """Deterministic checker used by tests and as a placeholder plugin."""

    name = "stub"

    def __init__(
        self,
        *,
        live: bool = True,
        score: float = 1.0,
        reason: str | None = None,
    ) -> None:
        self._live = live
        self._score = float(score)
        self._reason = reason

    def assess(self, image_bgr: np.ndarray, face: FaceRecord) -> tuple[bool, float, str | None]:
        reason = self._reason
        if not self._live and reason is None:
            reason = "stub_rejected"
        return self._live, self._score, reason


def build_liveness_checker(
    *, checker: str, min_score: float, reference_blur: float
) -> LivenessChecker:
    """Construct the configured checker. Unknown names fail closed."""
    if checker == "passive":
        return PassiveLivenessChecker(min_score=min_score, reference_blur=reference_blur)
    if checker == "stub":
        return StubLivenessChecker(live=True, score=1.0)
    raise ValueError(f"Unknown LIVENESS_CHECKER '{checker}'. Expected 'passive' or 'stub'.")


def apply_liveness(
    *,
    mode: str,
    checker: LivenessChecker,
    image_bgr: np.ndarray,
    face: FaceRecord,
    request_id: str | None = None,
    model_id: str | None = None,
) -> LivenessResult:
    """Run the hook according to ``mode``."""
    if mode == "off":
        return LivenessResult(mode="off", live=None, score=None, reason=None, checker=None)
    if mode not in {"observe", "enforce"}:
        raise ValueError(f"Unsupported liveness mode '{mode}'.")

    live, score, reason = checker.assess(image_bgr, face)
    score = float(np.clip(score, 0.0, 1.0))
    result = LivenessResult(
        mode=mode,
        live=bool(live),
        score=score,
        reason=None if live else reason,
        checker=getattr(checker, "name", "custom"),
    )
    if live:
        return result
    if mode == "observe":
        log_liveness_observation(
            request_id=request_id,
            model_id=model_id,
            score=score,
            reason=result.reason,
            checker=result.checker,
        )
        return result
    raise LivenessFailedError(
        "Liveness check failed.",
        details={
            "mode": mode,
            "score": score,
            "reason": result.reason,
            "checker": result.checker,
        },
        score=score,
    )
