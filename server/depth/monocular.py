"""
VisionAssist — Monocular depth estimation (MiDaS small).

Uses ``MiDaS_small`` to produce a relative inverse depth map from a single
RGB frame.  The small variant fits within Render's 512 MB RAM budget.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
import torch

from server.utils.logging import get_logger

_logger = get_logger(__name__)

# ── Module-level singletons ─────────────────────────────────────────────
_model: Any | None = None
_transform: Any | None = None
_device: torch.device = torch.device("cpu")


def _load_model() -> None:
    """Load MiDaS_small and its transform (once)."""
    global _model, _transform

    _logger.info("Loading MiDaS_small depth model …")
    t0 = time.perf_counter()

    try:
        _model = torch.hub.load(
            "intel-isl/MiDaS",
            "MiDaS_small",
            trust_repo=True,
        )
        _model.to(_device)
        _model.eval()

        midas_transforms = torch.hub.load(
            "intel-isl/MiDaS",
            "transforms",
            trust_repo=True,
        )
        _transform = midas_transforms.small_transform
    except Exception as exc:
        _logger.warning("MiDaS failed to load — depth estimation unavailable: %s", exc)
        _model = None
        _transform = None
        return

    elapsed = time.perf_counter() - t0
    _logger.info("MiDaS loaded in %.2f s", elapsed)


def _ensure_model() -> bool:
    """Ensure the model is loaded.  Returns ``True`` if ready."""
    if _model is None:
        _load_model()
    return _model is not None


def _depth_to_uncertainty(depth_value: float) -> str:
    """Map a normalised relative depth value to an uncertainty bucket.

    Higher relative depth ⇒ closer to camera ⇒ more certain.
    """
    if depth_value > 0.7:
        return "low"
    elif depth_value > 0.3:
        return "medium"
    else:
        return "high"


def estimate_depth(
    frame: np.ndarray,
    bboxes: list[list[int]],
) -> list[dict]:
    """Estimate relative depth for each bounding box region.

    Args:
        frame: BGR image (H×W×3, uint8).
        bboxes: List of ``[x, y, w, h]`` bounding boxes.

    Returns:
        List of dicts, one per bbox::

            {
                "distance_m": None,            # monocular cannot give metric
                "distance_relative": float,     # 0.0 – 1.0  (higher = closer)
                "uncertainty": "low" | "medium" | "high",
            }
    """
    if not bboxes:
        return []

    if not _ensure_model():
        # Fallback: return high-uncertainty stubs
        return [
            {"distance_m": None, "distance_relative": 0.0, "uncertainty": "high"}
            for _ in bboxes
        ]

    # Convert BGR → RGB for MiDaS
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Apply MiDaS transform
    input_batch = _transform(rgb).to(_device)  # type: ignore[misc]

    with torch.no_grad():
        prediction = _model(input_batch)  # type: ignore[misc]

    # Resize prediction to original frame size — shape: [1,1,H,W] or [1,H,W]
    if prediction.dim() == 2:
        prediction = prediction.unsqueeze(0).unsqueeze(0)  # [H,W] → [1,1,H,W]
    elif prediction.dim() == 3:
        prediction = prediction.unsqueeze(1)  # [1,H,W] → [1,1,H,W]

    prediction = torch.nn.functional.interpolate(
        prediction,
        size=frame.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze(0).squeeze(0)  # → [H,W]

    depth_map = prediction.cpu().numpy()

    # Normalise to 0–1 (inverse depth: higher = closer)
    d_min, d_max = depth_map.min(), depth_map.max()
    if d_max - d_min > 1e-6:
        depth_norm = (depth_map - d_min) / (d_max - d_min)
    else:
        depth_norm = np.zeros_like(depth_map)

    results: list[dict] = []
    for bbox in bboxes:
        x, y, w, h = bbox
        # Clamp to frame bounds
        y1 = max(0, y)
        y2 = min(frame.shape[0], y + h)
        x1 = max(0, x)
        x2 = min(frame.shape[1], x + w)

        if y2 <= y1 or x2 <= x1:
            results.append(
                {"distance_m": None, "distance_relative": 0.0, "uncertainty": "high"}
            )
            continue

        region = depth_norm[y1:y2, x1:x2]
        mean_depth = float(np.mean(region))

        results.append(
            {
                "distance_m": None,  # monocular — no metric distance
                "distance_relative": round(mean_depth, 4),
                "uncertainty": _depth_to_uncertainty(mean_depth),
            }
        )

    return results
