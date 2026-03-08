"""
VisionAssist — Server Configuration.

All runtime constants as a Pydantic BaseSettings class,
loaded from environment variables with .env fallback.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from env vars / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Model ────────────────────────────────────────────
    MODEL_PATH: str = "models/yolo11n.pt"
    INFERENCE_RESOLUTION: int = 320

    # ── Frame rate ───────────────────────────────────────
    TARGET_FPS: int = 3

    # ── Tracking & announcement ──────────────────────────
    COOLDOWN_SECONDS: float = 8.0
    DISTANCE_DELTA_M: float = 0.5

    # ── Speech ───────────────────────────────────────────
    VERBOSITY: Literal["brief", "normal", "verbose"] = "normal"
    TTS_MODE: Literal["client", "pyttsx3", "cloud"] = "client"

    # ── Depth ────────────────────────────────────────────
    DEPTH_MODE: Literal["monocular", "stereo"] = "monocular"
    DEPTH_META_PATH: str = "models/metadata/depth_meta.json"

    # ── Privacy ──────────────────────────────────────────
    STORE_FRAMES: bool = False

    # ── Logging ──────────────────────────────────────────
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # ── Server ───────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: str = "*"  # Comma-separated origins or "*"


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton of application settings."""
    return Settings()
