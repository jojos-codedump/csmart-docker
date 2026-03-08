"""
VisionAssist — Announcement rules.

Determines whether a tracked detection should be spoken aloud based on
first-seen status, distance delta, priority class membership, and cooldown.
"""

from __future__ import annotations

from server.config import get_settings
from server.inference.class_map import is_priority
from server.tracking.cooldown import CooldownManager


def should_announce(
    track_id: int,
    label: str,
    new_distance: float | None,
    prev_distance: float | None,
    first_seen: bool,
    cooldown: CooldownManager,
) -> bool:
    """Decide whether to announce a detection.

    Returns ``True`` if any of these conditions hold **and** the object is
    not on cooldown (unless it is a priority class):

    1. **First-seen** — object appears for the first time (FR-4.1).
    2. **Distance delta** — ``|new - prev| > DISTANCE_DELTA_M`` (FR-4.1).
    3. **Priority class** — always announce, bypass cooldown.

    Args:
        track_id: Unique ByteTrack ID.
        label: Detection label string.
        new_distance: Current distance (relative or metric).
        prev_distance: Previous distance, or ``None`` if first frame.
        first_seen: Whether this is the first detection of this object.
        cooldown: The active ``CooldownManager`` instance.

    Returns:
        ``True`` if the detection should be announced.
    """
    settings = get_settings()
    priority = is_priority(label)

    # Priority classes always get announced (bypass cooldown)
    if priority:
        return True

    # Check cooldown for non-priority objects
    if cooldown.is_on_cooldown(track_id):
        return False

    # First-seen rule
    if first_seen:
        return True

    # Distance delta rule
    if new_distance is not None and prev_distance is not None:
        delta = abs(new_distance - prev_distance)
        if delta > settings.DISTANCE_DELTA_M:
            return True

    return False
