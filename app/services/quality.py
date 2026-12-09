"""Quality gate applied before an embedding is returned or compared.

Thresholds are configuration, not hidden constants. A failed check produces
stable reason codes so callers can show a specific retry hint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from app.services.face_engine import FaceRecord


@dataclass(frozen=True)
class QualityThresholds:
    """Limits for one quality evaluation. Zero disables several of the checks."""

    enabled: bool = True
    min_faces: int = 1
    max_faces: int = 0  # 0 = no maximum
    min_face_px: int = 40
    min_det_score: float = 0.5
    min_blur: float = 8.0  # 0 disables; Laplacian variance of the face crop
    min_brightness: float = 40.0  # 0 disables the dark check
    max_brightness: float = 220.0
    max_roll_deg: float = 25.0  # >= 180 disables
    max_yaw: float = 0.45  # >= 1.5 disables; fraction of inter-eye distance
    max_pitch: float = 0.35  # >= 1 disables; deviation from a neutral nose ratio


@dataclass(frozen=True)
class QualityAssessment:
    accepted: bool
    reasons: tuple[str, ...]
    face_count: int
    face_size: float | None
    det_score: float | None
    blur: float | None
    brightness: float | None
    roll_deg: float | None
    yaw: float | None
    pitch: float | None

    def public_dict(self) -> dict[str, object]:
        return {
            "accepted": self.accepted,
            "face_size": _round(self.face_size),
            "det_score": _round(self.det_score, 6),
            "blur": _round(self.blur),
            "brightness": _round(self.brightness),
            "roll_deg": _round(self.roll_deg),
            "yaw": _round(self.yaw),
            "pitch": _round(self.pitch),
        }


def crop_face(image_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    """Return the face crop clipped to the image. Empty when the box misses the frame."""
    if image_bgr.size == 0:
        return image_bgr
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    left = max(0, min(width, int(math.floor(x1))))
    top = max(0, min(height, int(math.floor(y1))))
    right = max(0, min(width, int(math.ceil(x2))))
    bottom = max(0, min(height, int(math.ceil(y2))))
    if right <= left or bottom <= top:
        return image_bgr[0:0, 0:0]
    return image_bgr[top:bottom, left:right]


def evaluate_quality(
    image_bgr: np.ndarray,
    face: FaceRecord,
    *,
    face_count: int,
    thresholds: QualityThresholds,
) -> QualityAssessment:
    """Score one selected face. When the gate is disabled, metrics are still filled."""
    reasons: list[str] = []
    face_size = _face_size(face.bbox)
    if thresholds.min_faces and face_count < thresholds.min_faces:
        reasons.append("too_few_faces")
    if thresholds.max_faces and face_count > thresholds.max_faces:
        reasons.append("too_many_faces")
    if thresholds.min_face_px and face_size < float(thresholds.min_face_px):
        reasons.append("face_too_small")
    if face.det_score < thresholds.min_det_score:
        reasons.append("low_det_score")

    blur, brightness = _appearance(image_bgr, face.bbox, thresholds, reasons)
    roll, yaw, pitch = _pose(face.landmarks)
    _check_pose(roll, yaw, pitch, thresholds, reasons)

    accepted = not reasons
    reported = tuple(reasons)
    if not thresholds.enabled:
        accepted = True
        reported = ()
    return QualityAssessment(
        accepted=accepted,
        reasons=reported,
        face_count=face_count,
        face_size=face_size,
        det_score=float(face.det_score),
        blur=blur,
        brightness=brightness,
        roll_deg=roll,
        yaw=yaw,
        pitch=pitch,
    )


def _appearance(
    image_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    thresholds: QualityThresholds,
    reasons: list[str],
) -> tuple[float | None, float | None]:
    crop = crop_face(image_bgr, bbox)
    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        reasons.append("face_out_of_frame")
        return None, None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    brightness = float(np.clip(gray.mean(), 0.0, 255.0))
    if gray.shape[0] >= 3 and gray.shape[1] >= 3:
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if not math.isfinite(blur):
            blur = 0.0
    else:
        blur = 0.0
    if thresholds.min_blur and blur < thresholds.min_blur:
        reasons.append("too_blurry")
    if thresholds.min_brightness and brightness < thresholds.min_brightness:
        reasons.append("too_dark")
    if brightness > thresholds.max_brightness:
        reasons.append("too_bright")
    return blur, brightness


def _check_pose(
    roll: float | None,
    yaw: float | None,
    pitch: float | None,
    thresholds: QualityThresholds,
    reasons: list[str],
) -> None:
    roll_on = thresholds.max_roll_deg < 180
    yaw_on = thresholds.max_yaw < 1.5
    pitch_on = thresholds.max_pitch < 1
    if not (roll_on or yaw_on or pitch_on):
        return
    if roll is None or yaw is None or pitch is None:
        reasons.append("pose_unavailable")
        return
    if roll_on and abs(roll) > thresholds.max_roll_deg:
        reasons.append("roll_too_high")
    if yaw_on and abs(yaw) > thresholds.max_yaw:
        reasons.append("yaw_too_high")
    if pitch_on and abs(pitch) > thresholds.max_pitch:
        reasons.append("pitch_too_high")


def _pose(
    landmarks: list[tuple[float, float]],
) -> tuple[float | None, float | None, float | None]:
    """Estimate roll (degrees), yaw (eye-distance fraction), and pitch (neutral offset).

    Uses the five detector landmarks: left eye, right eye, nose, mouth corners.
    This is a gate, not a calibrated head-pose model.
    """
    if len(landmarks) < 5:
        return None, None, None
    left_eye, right_eye, nose, left_mouth, right_mouth = landmarks[:5]
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    eye_dist = math.hypot(dx, dy)
    if eye_dist < 1e-3:
        return None, None, None
    roll = math.degrees(math.atan2(dy, dx))
    eye_mid_x = (left_eye[0] + right_eye[0]) / 2.0
    eye_mid_y = (left_eye[1] + right_eye[1]) / 2.0
    yaw = (nose[0] - eye_mid_x) / eye_dist
    mouth_y = (left_mouth[1] + right_mouth[1]) / 2.0
    span = mouth_y - eye_mid_y
    if abs(span) < 1e-3:
        return roll, yaw, None
    pitch = ((nose[1] - eye_mid_y) / span) - 0.5
    return roll, yaw, pitch


def _face_size(bbox: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = bbox
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return min(width, height)


def _round(value: float | None, digits: int = 4) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)
