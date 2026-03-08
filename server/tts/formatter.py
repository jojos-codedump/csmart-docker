"""
VisionAssist — Speech announcement formatter.

Builds the spoken string per FR-5.1 verbosity levels and the SRS ethical
requirement: when ``uncertainty == "high"`` we prepend ``"possibly"`` and
omit numeric distance.
"""

from __future__ import annotations


def format_announcement(
    label: str,
    distance_relative: float | None,
    distance_m: float | None,
    uncertainty: str,
    relative_position: str,
    verbosity: str = "normal",
) -> str:
    """Build a speech-ready string for a single detection.

    Verbosity modes (FR-5.1):
    - **brief**:   ``"Chair, ahead-right."``
    - **normal**:  ``"Chair, roughly 2 meters, ahead-right."``
    - **verbose**: ``"Chair detected with low uncertainty, approximately
                     2 meters away, ahead to your right."``

    When ``uncertainty == "high"``:
    - Prepend ``"possibly"`` to the label.
    - Omit any numeric distance (SRS Section 7 ethical requirement).

    Args:
        label: Detection label (e.g., ``"chair"``).
        distance_relative: Normalised relative depth (0–1), may be ``None``.
        distance_m: Metric distance in metres, may be ``None``.
        uncertainty: ``"low"`` | ``"medium"`` | ``"high"``.
        relative_position: ``"front-left"`` | ``"center"`` | ``"front-right"``.
        verbosity: ``"brief"`` | ``"normal"`` | ``"verbose"``.

    Returns:
        A human-readable speech string.
    """
    high_unc = uncertainty == "high"

    # Build display label
    display_label = f"possibly {label}" if high_unc else label.capitalize()

    # Build distance phrase
    if high_unc or (distance_m is None and distance_relative is None):
        dist_phrase = ""
    elif distance_m is not None:
        dist_phrase = f"roughly {distance_m:.0f} meters"
    elif distance_relative is not None:
        # Convert relative depth to approximate metres (rough heuristic)
        approx_m = _relative_to_approx_meters(distance_relative)
        dist_phrase = f"roughly {approx_m:.0f} meters"
    else:
        dist_phrase = ""

    # Build position phrase
    pos_spoken = _position_to_spoken(relative_position, verbosity)

    # ── Assemble by verbosity ───────────────────────────────────────
    if verbosity == "brief":
        return f"{display_label}, {pos_spoken}."

    if verbosity == "verbose":
        unc_word = f"with {uncertainty} uncertainty"
        if dist_phrase:
            return (
                f"{display_label} detected {unc_word}, "
                f"approximately {dist_phrase.replace('roughly ', '')} away, "
                f"{pos_spoken}."
            )
        return f"{display_label} detected {unc_word}, {pos_spoken}."

    # Normal (default)
    if dist_phrase:
        return f"{display_label}, {dist_phrase}, {pos_spoken}."
    return f"{display_label}, {pos_spoken}."


def _relative_to_approx_meters(rel: float) -> float:
    """Rough heuristic: convert normalised depth (0–1) to metres.

    Higher ``rel`` → closer → fewer metres.  This is intentionally
    approximate; accurate numbers require calibration.
    """
    if rel < 0.01:
        return 10.0
    return round(1.0 / rel, 1)


def _position_to_spoken(pos: str, verbosity: str = "normal") -> str:
    """Convert position code to a natural spoken phrase."""
    mapping_verbose = {
        "front-left": "ahead to your left",
        "center": "directly ahead",
        "front-right": "ahead to your right",
    }
    mapping_short = {
        "front-left": "ahead-left",
        "center": "ahead",
        "front-right": "ahead-right",
    }
    if verbosity == "verbose":
        return mapping_verbose.get(pos, pos)
    return mapping_short.get(pos, pos)
