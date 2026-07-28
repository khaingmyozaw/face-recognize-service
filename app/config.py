"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the Face Recognition Service.

    All values are read from environment variables (or a local `.env` file).
    Do NOT hard-code secrets in this file; the API_KEY must always come from env.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    api_key: str = Field(..., min_length=8, description="Shared secret sent in X-API-Key header.")

    host: str = "0.0.0.0"
    port: int = 8088
    workers: int = 1
    log_level: str = "INFO"
    cors_origins: str = "*"

    model_name: str = "buffalo_l"
    model_root: Path = Path("./models")
    det_size: str = "640,640"
    ort_providers: str = "CPUExecutionProvider"
    ctx_id: int = -1

    min_face_confidence: float = Field(0.5, ge=0.0, le=1.0)
    match_threshold: float = Field(0.40, ge=-1.0, le=1.0)

    max_image_mb: int = Field(10, ge=1, le=100)
    max_identify_candidates: int = Field(10_000, ge=1)

    max_video_mb: int = Field(50, ge=1, le=1024)
    video_sample_fps: float = Field(1.0, gt=0.0, le=30.0)
    video_max_frames: int = Field(32, ge=1, le=1024)
    video_min_frames_with_face: int = Field(1, ge=1)

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        normalized = value.upper()
        allowed = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}
        if normalized not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return normalized

    @field_validator("det_size")
    @classmethod
    def _validate_det_size(cls, value: str) -> str:
        parts = [p.strip() for p in value.split(",")]
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise ValueError('det_size must be "W,H" with positive integers, e.g. "640,640"')
        if any(int(p) <= 0 for p in parts):
            raise ValueError("det_size dimensions must be > 0")
        return f"{parts[0]},{parts[1]}"

    def det_size_tuple(self) -> tuple[int, int]:
        w, h = self.det_size.split(",")
        return int(w), int(h)

    def providers_list(self) -> list[str]:
        return [p.strip() for p in self.ort_providers.split(",") if p.strip()]

    def cors_origins_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def max_image_bytes(self) -> int:
        return self.max_image_mb * 1024 * 1024

    def max_video_bytes(self) -> int:
        return self.max_video_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return the singleton settings instance (cached)."""
    return Settings()
