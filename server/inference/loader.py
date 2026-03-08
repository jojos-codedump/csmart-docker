"""
VisionAssist — YOLO model loader.

Provides a module-level singleton so the model is loaded exactly once
and reused across all requests (critical for latency on Render free tier).

Requires ultralytics >= 8.3.0 for YOLO11 model support and
PyTorch 2.x compatibility (torch.load weights_only handling).
"""

from __future__ import annotations

import os
import time
from typing import Optional

from server.utils.logging import get_logger

_logger = get_logger(__name__)

# Module-level singleton — set once, never replaced
_model = None          # type: Optional[object]
_load_error: Optional[str] = None


def get_model():
    """Return the cached YOLO model instance.

    On first call the model is loaded from disk.  A failed load is cached
    so we raise immediately on subsequent calls rather than retrying and
    blocking every frame.

    Raises:
        RuntimeError: When the model previously failed to load.
    """
    global _model, _load_error

    if _model is not None:
        return _model

    if _load_error is not None:
        raise RuntimeError(f"YOLO model previously failed to load: {_load_error}")

    from ultralytics import YOLO
    from server.config import get_settings

    settings = get_settings()
    model_path = settings.MODEL_PATH

    _logger.info("Loading YOLO model from %s …", model_path)
    t0 = time.perf_counter()

    try:
        _model = YOLO(model_path)
        elapsed = time.perf_counter() - t0
        _logger.info("YOLO model loaded in %.2f s", elapsed)
        return _model

    except Exception as exc:
        _load_error = str(exc)
        _logger.error("YOLO model load failed: %s", exc)
        raise RuntimeError(_load_error) from exc


def get_model_version() -> str:
    """Return a human-readable model version string."""
    from server.config import get_settings
    settings = get_settings()
    basename = os.path.basename(settings.MODEL_PATH)
    return f"detector-{basename}"
