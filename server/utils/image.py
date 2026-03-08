"""
VisionAssist — Image utilities.

Provides JPEG decode/encode and inference-ready resizing via OpenCV.
"""

from __future__ import annotations

import cv2
import numpy as np


def decode_jpeg(data: bytes) -> np.ndarray:
    """Decode incoming JPEG bytes to a BGR numpy array.

    Args:
        data: Raw JPEG bytes received from the client.

    Returns:
        BGR image as ``np.ndarray`` (H×W×3, uint8).

    Raises:
        ValueError: If the data cannot be decoded as an image.
    """
    if not data:
        raise ValueError("Received empty image data.")

    try:
        buf = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Failed to decode JPEG data — invalid or corrupt image bytes.")
        return frame
    except Exception as e:
        raise ValueError(f"Image decode failed: {e}")


def resize_for_inference(frame: np.ndarray, size: int = 320) -> np.ndarray:
    """Resize a frame to ``size×size`` for model inference.

    Uses ``cv2.INTER_LINEAR`` for a good speed/quality balance.

    Args:
        frame: BGR image (H×W×3).
        size: Target square dimension (default 320 per NFR-1.1).

    Returns:
        Resized BGR image (size×size×3).
    """
    return cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    """Encode a BGR numpy array to JPEG bytes.

    Args:
        frame: BGR image (H×W×3).
        quality: JPEG compression quality (0–100).

    Returns:
        JPEG-encoded bytes.

    Raises:
        ValueError: If encoding fails.
    """
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Failed to encode frame to JPEG.")
    return buf.tobytes()
