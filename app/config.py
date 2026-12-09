"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the Face Recognition Service.

    All values are read from environment variables (or a local ``.env`` file).
    Do NOT hard-code secrets in this file. ``API_KEY`` and ``API_KEYS`` must
    always come from the environment. They are hashed before comparison and
    are never written to the audit log.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    api_key: str = Field(..., min_length=8, description="Full-access key sent in X-API-Key.")
    # JSON list of extra keys. Empty means only API_KEY (named "default") is active.
    api_keys: str = ""

    host: str = "0.0.0.0"
    port: int = 8088
    workers: int = 1
    log_level: str = "INFO"
    cors_origins: str = "*"

    # Engine seam. Only "insightface" is built in; other names fail at startup
    # so a deployment cannot silently fall back to a different model.
    face_engine: str = "insightface"

    model_name: str = "buffalo_l"
    # Optional overrides. Empty values are derived from the loaded recognition file.
    model_id: str = ""
    model_version: str = ""
    model_root: Path = Path("./models")
    # Comma-separated InsightFace modules. Detection is required. Recognition is
    # required for embed/verify. Age, gender, and extra landmarks are omitted.
    model_modules: str = "detection,recognition"
    det_size: str = "640,640"
    ort_providers: str = "CPUExecutionProvider"
    ort_intra_op_threads: int = Field(1, ge=1, le=64)
    ctx_id: int = -1

    min_face_confidence: float = Field(0.5, ge=0.0, le=1.0)
    match_threshold: float = Field(0.40, ge=-1.0, le=1.0)

    max_image_mb: int = Field(10, ge=1, le=100)
    max_identify_candidates: int = Field(10_000, ge=1)

    max_video_mb: int = Field(50, ge=1, le=1024)
    video_sample_fps: float = Field(1.0, gt=0.0, le=30.0)
    video_max_frames: int = Field(32, ge=1, le=1024)
    video_min_frames_with_face: int = Field(1, ge=1)

    quality_enabled: bool = True
    quality_min_faces: int = Field(1, ge=0)
    quality_max_faces: int = Field(0, ge=0, description="0 disables the maximum.")
    quality_min_face_px: int = Field(40, ge=0)
    quality_min_det_score: float = Field(0.5, ge=0.0, le=1.0)
    quality_min_blur: float = Field(8.0, ge=0.0)
    quality_min_brightness: float = Field(40.0, ge=0.0, le=255.0)
    quality_max_brightness: float = Field(220.0, ge=0.0, le=255.0)
    quality_max_roll_deg: float = Field(25.0, ge=0.0, le=180.0)
    quality_max_yaw: float = Field(0.45, ge=0.0, le=2.0)
    quality_max_pitch: float = Field(0.35, ge=0.0, le=1.0)

    liveness_mode: str = "off"
    liveness_checker: str = "passive"
    liveness_min_score: float = Field(0.5, ge=0.0, le=1.0)
    liveness_reference_blur: float = Field(80.0, gt=0.0)

    # 0 disables a limiter. Defaults are per process, per minute / five minutes.
    rate_limit_per_key: int = Field(120, ge=0)
    rate_limit_window_seconds: float = Field(60.0, gt=0.0)
    verify_subject_limit: int = Field(10, ge=0)
    verify_subject_window_seconds: float = Field(300.0, gt=0.0)

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        normalized = value.upper()
        allowed = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}
        if normalized not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return normalized

    @field_validator("face_engine")
    @classmethod
    def _validate_face_engine(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized != "insightface":
            raise ValueError("FACE_ENGINE must be 'insightface'.")
        return normalized

    @field_validator("liveness_mode")
    @classmethod
    def _validate_liveness_mode(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"off", "observe", "enforce"}:
            raise ValueError("LIVENESS_MODE must be off, observe, or enforce.")
        return normalized

    @field_validator("liveness_checker")
    @classmethod
    def _validate_liveness_checker(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"passive", "stub"}:
            raise ValueError("LIVENESS_CHECKER must be passive or stub.")
        return normalized

    @field_validator("model_modules")
    @classmethod
    def _validate_model_modules(cls, value: str) -> str:
        parts = [part.strip() for part in value.split(",") if part.strip()]
        if "detection" not in parts:
            raise ValueError("MODEL_MODULES must include detection.")
        return ",".join(parts)

    @field_validator("det_size")
    @classmethod
    def _validate_det_size(cls, value: str) -> str:
        parts = [p.strip() for p in value.split(",")]
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise ValueError('det_size must be "W,H" with positive integers, e.g. "640,640"')
        if any(int(p) <= 0 for p in parts):
            raise ValueError("det_size dimensions must be > 0")
        return f"{parts[0]},{parts[1]}"

    @field_validator("api_keys")
    @classmethod
    def _validate_api_keys(cls, value: str) -> str:
        from app.core.api_keys import parse_extra_keys

        parse_extra_keys(value)
        return "" if not value.strip() else value

    @model_validator(mode="after")
    def _check_brightness_range(self) -> Settings:
        if self.quality_min_brightness > self.quality_max_brightness:
            raise ValueError("QUALITY_MIN_BRIGHTNESS cannot exceed QUALITY_MAX_BRIGHTNESS.")
        return self

    def det_size_tuple(self) -> tuple[int, int]:
        width, height = self.det_size.split(",")
        return int(width), int(height)

    def providers_list(self) -> list[str]:
        return [p.strip() for p in self.ort_providers.split(",") if p.strip()]

    def modules_list(self) -> list[str]:
        return [part.strip() for part in self.model_modules.split(",") if part.strip()]

    def cors_origins_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def max_image_bytes(self) -> int:
        return self.max_image_mb * 1024 * 1024

    def max_video_bytes(self) -> int:
        return self.max_video_mb * 1024 * 1024

    def quality_thresholds(self):
        """Build the quality-gate dataclass without a circular import at class level."""
        from app.services.quality import QualityThresholds

        return QualityThresholds(
            enabled=self.quality_enabled,
            min_faces=self.quality_min_faces,
            max_faces=self.quality_max_faces,
            min_face_px=self.quality_min_face_px,
            min_det_score=self.quality_min_det_score,
            min_blur=self.quality_min_blur,
            min_brightness=self.quality_min_brightness,
            max_brightness=self.quality_max_brightness,
            max_roll_deg=self.quality_max_roll_deg,
            max_yaw=self.quality_max_yaw,
            max_pitch=self.quality_max_pitch,
        )


@lru_cache
def get_settings() -> Settings:
    """Return the singleton settings instance (cached)."""
    return Settings()
