"""
VisionAssist — Depth estimation dispatcher.

Routes to monocular or stereo backend based on ``DEPTH_MODE`` config.
Applies optional calibration scale factor for approximate metric conversion.
"""

from __future__ import annotations

import numpy as np

from server.config import get_settings
from server.depth import monocular, stereo
from server.depth.calibration import load_calibration
from server.utils.logging import get_logger

_logger = get_logger(__name__)

# Cached calibration scale factor
_scale_factor: float | None = None
_scale_loaded: bool = False


def _get_scale() -> float | None:
    """Load and cache the calibration scale factor."""
    global _scale_factor, _scale_loaded
    if not _scale_loaded:
        _scale_factor = load_calibration()
        _scale_loaded = True
        if _scale_factor is not None:
            _logger.info("Using depth scale factor: %.4f", _scale_factor)
    return _scale_factor


def estimate(
    frame: np.ndarray,
    bboxes: list[list[int]],
) -> list[dict]:
    """Estimate depth for each bounding box.

    Routes to the monocular or stereo backend.  For monocular results,
    if a calibration scale factor is available, an approximate ``distance_m``
    is calculated as ``scale_factor / distance_relative``.

    Args:
        frame: BGR image (H×W×3, uint8).
        bboxes: List of ``[x, y, w, h]`` bounding boxes.

    Returns:
        List of depth dicts (one per bbox).
    """
    settings = get_settings()

    if settings.DEPTH_MODE == "stereo":
        return stereo.estimate_depth(frame, bboxes)

    # Monocular path
    depths = monocular.estimate_depth(frame, bboxes)

    # Apply calibration if available
    scale = _get_scale()
    if scale is not None:
        for d in depths:
            rel = d.get("distance_relative", 0.0)
            if rel > 1e-6:
                d["distance_m"] = round(scale / rel, 2)

    return depths
