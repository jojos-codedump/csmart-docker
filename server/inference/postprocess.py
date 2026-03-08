"""
VisionAssist — Postprocessing for YOLO results.

Converts raw Ultralytics ``Results`` objects into a normalised list of
detection dictionaries used by downstream modules.
"""

from __future__ import annotations

from typing import Any

from server.inference.class_map import get_label


def compute_relative_position(bbox_cx: float, frame_width: int) -> str:
    """Map a bounding box center-x to a spoken positional label.

    Divides the frame into thirds:
    - Left third   → ``"front-left"``
    - Centre third → ``"center"``
    - Right third  → ``"front-right"``

    Args:
        bbox_cx: Horizontal centre of the bounding box (pixels).
        frame_width: Width of the frame (pixels).

    Returns:
        One of ``"front-left"``, ``"center"``, ``"front-right"``.
    """
    third = frame_width / 3.0
    if bbox_cx < third:
        return "front-left"
    elif bbox_cx < 2 * third:
        return "center"
    else:
        return "front-right"


def postprocess(results: Any, frame_width: int) -> list[dict]:
    """Convert Ultralytics ``Results`` into a list of detection dicts.

    Each dict contains:
    - ``label`` (str)
    - ``confidence`` (float, 0.0–1.0)
    - ``bbox`` ([x, y, w, h] in pixel coords)
    - ``relative_position`` (str)
    - ``class_id`` (int, COCO class index)

    Args:
        results: A single ``ultralytics.engine.results.Results`` object.
        frame_width: Width of the input frame in pixels.

    Returns:
        List of normalised detection dictionaries.
    """
    detections: list[dict] = []

    if results.boxes is None or len(results.boxes) == 0:
        return detections

    boxes = results.boxes
    for i in range(len(boxes)):
        # xyxy → x, y, w, h
        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
        x = int(x1)
        y = int(y1)
        w = int(x2 - x1)
        h = int(y2 - y1)
        bbox_cx = (x1 + x2) / 2.0

        class_id = int(boxes.cls[i].item())
        confidence = float(boxes.conf[i].item())

        detections.append(
            {
                "label": get_label(class_id),
                "confidence": round(confidence, 4),
                "bbox": [x, y, w, h],
                "relative_position": compute_relative_position(bbox_cx, frame_width),
                "class_id": class_id,
            }
        )

    return detections
