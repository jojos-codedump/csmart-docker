"""
VisionAssist — Multi-object tracker.

Wraps Ultralytics' built-in ByteTrack.  When ``model.track()`` is used
instead of ``model.predict()``, YOLO returns persistent object IDs.

This module maintains a ``tracked_objects`` dict keyed by track ID.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from server.config import get_settings
from server.inference.loader import get_model
from server.inference.postprocess import postprocess
from server.utils.logging import get_logger

_logger = get_logger(__name__)


class Tracker:
    """Persistent multi-object tracker backed by YOLO + ByteTrack."""

    def __init__(self) -> None:
        # track_id → {label, bbox, distance_m, distance_relative,
        #             uncertainty, relative_position, last_seen}
        self.tracked_objects: dict[int, dict] = {}

    def update(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.45,
    ) -> list[dict]:
        """Run YOLO tracking on a frame and merge results into state.

        Args:
            frame: BGR image (H×W×3, uint8).
            conf_threshold: Confidence threshold.

        Returns:
            List of tracked detection dicts with ``track_id`` assigned.
        """
        model = get_model()
        settings = get_settings()

        results = model.track(
            source=frame,
            conf=conf_threshold,
            imgsz=settings.INFERENCE_RESOLUTION,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        frame_width = frame.shape[1]
        raw_dets = postprocess(results[0], frame_width)

        # Extract track IDs assigned by ByteTrack
        boxes = results[0].boxes
        tracked_dets: list[dict] = []

        for i, det in enumerate(raw_dets):
            track_id: int | None = None
            if boxes is not None and boxes.id is not None and i < len(boxes.id):
                track_id = int(boxes.id[i].item())

            if track_id is None:
                # ByteTrack couldn't assign an ID — skip
                continue

            det["track_id"] = track_id
            now = time.time()

            # First-seen flag
            det["first_seen"] = track_id not in self.tracked_objects

            # Update tracked state
            prev = self.tracked_objects.get(track_id)
            det["prev_distance"] = (
                prev.get("distance_relative") if prev else None
            )

            self.tracked_objects[track_id] = {
                "label": det["label"],
                "bbox": det["bbox"],
                "relative_position": det["relative_position"],
                "last_seen": now,
            }

            tracked_dets.append(det)

        return tracked_dets

    def update_depth(self, track_id: int, distance_relative: float | None) -> None:
        """Patch depth info into the tracked object state after depth estimation.

        Must be called after estimate_depth() populates distance_relative,
        so the next frame can retrieve it as prev_distance.
        """
        if track_id in self.tracked_objects and distance_relative is not None:
            self.tracked_objects[track_id]["distance_relative"] = distance_relative

    def purge_stale(self, max_age_s: float = 30.0) -> None:
        """Remove entries not seen for ``max_age_s`` seconds."""
        cutoff = time.time() - max_age_s
        stale = [tid for tid, obj in self.tracked_objects.items() if obj["last_seen"] < cutoff]
        for tid in stale:
            del self.tracked_objects[tid]

    def reset(self) -> None:
        """Clear all tracking state (e.g., user pressed 'R')."""
        self.tracked_objects.clear()
