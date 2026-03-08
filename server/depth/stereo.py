"""
VisionAssist — Stereo depth estimation (stub).

Placeholder matching the monocular interface.  Returns a fixed metric
distance so downstream code compiles and runs.

# TODO: integrate stereo camera input (two-view disparity → metric depth).
"""

from __future__ import annotations

import numpy as np


def estimate_depth(
    frame: np.ndarray,
    bboxes: list[list[int]],
) -> list[dict]:
    """Estimate metric depth from a stereo pair.

    **Stub implementation** — returns synthetic values.

    Args:
        frame: BGR image (H×W×3, uint8).
        bboxes: List of ``[x, y, w, h]`` bounding boxes.

    Returns:
        List of dicts with ``distance_m``, ``distance_relative``, and
        ``uncertainty`` for each bbox.
    """
    # TODO: integrate stereo camera input
    return [
        {
            "distance_m": 2.0,
            "distance_relative": 0.5,
            "uncertainty": "low",
        }
        for _ in bboxes
    ]
