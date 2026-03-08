"""
VisionAssist — Structured JSON logging.

Provides a custom JSON formatter and a ``get_logger`` factory so every
module emits consistent structured logs that CI and monitoring can parse.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone


class JSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects.

    Fields: ``timestamp``, ``level``, ``module``, ``message``, ``frame_id``.
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "module": record.module,
            "message": record.getMessage(),
        }
        # Optional frame_id injected via `extra={"frame_id": ...}`
        frame_id = getattr(record, "frame_id", None)
        if frame_id is not None:
            log_entry["frame_id"] = frame_id

        return json.dumps(log_entry, ensure_ascii=False)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a logger configured with the JSON formatter.

    Args:
        name: Logger name (typically ``__name__``).
        level: Log level string (``DEBUG``, ``INFO``, etc.).

    Returns:
        Configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger
