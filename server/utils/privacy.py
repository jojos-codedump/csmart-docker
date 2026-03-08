"""
VisionAssist — Privacy utilities.

Controls whether raw frames are stored and strips sensitive
image references from detection results per NFR-3.2.
"""

from __future__ import annotations

from server.config import get_settings


def should_store_frame() -> bool:
    """Return ``True`` only if ``STORE_FRAMES`` is enabled in config.

    By default this returns ``False`` — no raw frame bytes are persisted.
    """
    return get_settings().STORE_FRAMES


def anonymize_detection(det: dict) -> dict:
    """Strip raw image references from a detection dict.

    Keeps only: ``label``, ``confidence``, ``bbox``, ``distance_m``,
    ``distance_relative``, ``uncertainty``, ``relative_position``,
    ``track_id``, ``announcement``.

    Args:
        det: A detection dictionary that may contain extra fields.

    Returns:
        A new dict with only privacy-safe fields.
    """
    allowed_keys = {
        "id",
        "label",
        "confidence",
        "bbox",
        "distance_m",
        "distance_relative",
        "uncertainty",
        "relative_position",
        "track_id",
        "announcement",
        "timestamp",
    }
    return {k: v for k, v in det.items() if k in allowed_keys}
