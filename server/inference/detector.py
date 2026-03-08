"""
VisionAssist — Object detector.

This is the **only** module that calls ``ultralytics`` directly.
All other modules interact with detection results through the normalised
dict format produced by ``postprocess.py``.
"""

from __future__ import annotations

import numpy as np

from server.config import get_settings
from server.inference.loader import get_model
from server.inference.postprocess import postprocess
from server.utils.logging import get_logger

_logger = get_logger(__name__)


def detect(frame: np.ndarray, conf_threshold: float = 0.45) -> list[dict]:
    """Run YOLO object detection on a single frame.

    Args:
        frame: BGR image as ``np.ndarray`` (H×W×3, uint8).
        conf_threshold: Minimum confidence to keep a detection.

    Returns:
        List of detection dicts (see ``postprocess.postprocess``).
    """
    model = get_model()
    settings = get_settings()

    results = model.predict(
        source=frame,
        conf=conf_threshold,
        imgsz=settings.INFERENCE_RESOLUTION,
        verbose=False,
    )

    # model.predict returns a list; we only sent one frame
    frame_width = frame.shape[1]
    return postprocess(results[0], frame_width)
