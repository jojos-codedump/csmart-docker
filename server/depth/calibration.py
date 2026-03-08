"""
VisionAssist — Depth calibration utilities.

Manages the scale factor stored in ``models/metadata/depth_meta.json``
that converts MiDaS relative depth to approximate metric distances.
"""

from __future__ import annotations

import json
import os

from server.utils.logging import get_logger

_logger = get_logger(__name__)

_DEFAULT_META_PATH = os.path.join("models", "metadata", "depth_meta.json")


def calibrate_scale(known_distance_m: float, depth_value: float) -> float:
    """Compute a scale factor from a single known-distance measurement.

    ``metric_distance ≈ scale_factor / depth_value``

    Args:
        known_distance_m: Ground-truth distance in metres.
        depth_value: MiDaS normalised relative depth at that point.

    Returns:
        The computed scale factor.
    """
    if abs(depth_value) < 1e-8:
        _logger.warning("depth_value ≈ 0 — cannot compute scale factor")
        return 1.0
    return known_distance_m * depth_value


def save_calibration(
    scale_factor: float,
    meta_path: str = _DEFAULT_META_PATH,
) -> None:
    """Persist the scale factor to ``depth_meta.json``.

    Args:
        scale_factor: Value to store.
        meta_path: Path to the metadata JSON file.
    """
    data = {"scale_factor": scale_factor}
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    _logger.info("Saved depth calibration (scale_factor=%.4f) to %s", scale_factor, meta_path)


def load_calibration(meta_path: str = _DEFAULT_META_PATH) -> float | None:
    """Load the scale factor from ``depth_meta.json``.

    Returns ``None`` when:
    - File does not exist
    - ``calibrated`` flag is ``false`` (i.e., user hasn't run calibration yet)
    - ``scale_factor`` is null or missing

    Returns:
        The scale factor as a float, or ``None`` if uncalibrated.
    """
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        # Respect the calibrated flag
        if not data.get("calibrated", True):
            return None

        raw = data.get("scale_factor")
        if raw is None:
            return None
        return float(raw)
    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        _logger.warning("Failed to read depth calibration: %s", exc)
        return None
