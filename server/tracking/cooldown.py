"""
VisionAssist — Cooldown manager.

Prevents the same object from being announced more than once within the
``COOLDOWN_SECONDS`` window (FR-4.2).
"""

from __future__ import annotations

import time

from server.config import get_settings


class CooldownManager:
    """Tracks per-object announcement timestamps."""

    def __init__(self) -> None:
        # track_id → last_announced_at (epoch float)
        self._timestamps: dict[int, float] = {}

    def is_on_cooldown(self, track_id: int) -> bool:
        """Return ``True`` if the object was announced recently.

        Uses ``COOLDOWN_SECONDS`` from settings.
        """
        last = self._timestamps.get(track_id)
        if last is None:
            return False
        cooldown = get_settings().COOLDOWN_SECONDS
        return (time.time() - last) < cooldown

    def mark_announced(self, track_id: int) -> None:
        """Record the current time as the last announcement for this object."""
        self._timestamps[track_id] = time.time()

    def clear_stale(self, max_age_s: float = 30.0) -> None:
        """Remove entries older than ``max_age_s`` seconds."""
        cutoff = time.time() - max_age_s
        stale = [tid for tid, ts in self._timestamps.items() if ts < cutoff]
        for tid in stale:
            del self._timestamps[tid]

    def reset(self) -> None:
        """Clear all cooldown state."""
        self._timestamps.clear()
