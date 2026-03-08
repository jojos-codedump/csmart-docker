"""
VisionAssist — Offline / Local mode runner (Raspberry Pi Edition).

Standalone script that uses the camera directly via OpenCV,
runs object detection + depth estimation, and announces results
via pyttsx3 (espeak backend on Linux).

Usage (inside Docker):
    python offline/run_local.py

Usage (standalone):
    python offline/run_local.py
"""

from __future__ import annotations

import os
import sys
import time

import yaml

# Ensure the project root is on the path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)


def load_config(path: str = None) -> dict:
    """Load configuration from ``local_config.yaml``."""
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "local_config.yaml")
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def main() -> None:
    import cv2
    import numpy as np

    from server.config import get_settings
    from server.depth.estimator import estimate as estimate_depth
    from server.inference.detector import detect
    from server.tts.formatter import format_announcement
    from server.tracking.cooldown import CooldownManager
    from server.tracking.rules import should_announce

    # Load local config
    cfg = load_config()
    model_path = cfg.get("model_path", "models/yolo11n.pt")
    resolution = cfg.get("inference_resolution", 320)
    target_fps = cfg.get("target_fps", 1)
    cooldown_seconds = cfg.get("cooldown_seconds", 8)
    verbosity = cfg.get("verbosity", "normal")
    tts_mode = cfg.get("tts_mode", "pyttsx3")

    # Override settings via env
    os.environ.setdefault("MODEL_PATH", model_path)
    os.environ.setdefault("INFERENCE_RESOLUTION", str(resolution))
    os.environ.setdefault("COOLDOWN_SECONDS", str(cooldown_seconds))
    os.environ.setdefault("VERBOSITY", verbosity)
    os.environ.setdefault("TTS_MODE", tts_mode)

    # TTS engine
    tts_engine = None
    if tts_mode == "pyttsx3":
        try:
            from server.tts.pyttsx3_tts import Pyttsx3TTS
            tts_engine = Pyttsx3TTS()
        except Exception as exc:
            print(f"[WARN] TTS init failed (continuing without speech): {exc}")

    cooldown = CooldownManager()
    interval = 1.0 / target_fps

    print(f"[VisionAssist] Starting on Raspberry Pi (FPS={target_fps}, verbosity={verbosity})")
    print("[VisionAssist] Press 'q' to quit")

    # Try multiple camera indices
    cap = None
    for cam_idx in [0, 1, 2]:
        cap = cv2.VideoCapture(cam_idx)
        if cap.isOpened():
            print(f"[VisionAssist] Camera opened at /dev/video{cam_idx}")
            break
        cap.release()
        cap = None

    if cap is None:
        print("[ERROR] Cannot open camera.")
        print("        Make sure a USB webcam is connected.")
        print("        Check with: ls /dev/video*")
        sys.exit(1)

    # Set a reasonable resolution for Pi
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frame_counter = 0
    tracked: dict[str, dict] = {}

    try:
        while True:
            t0 = time.time()

            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to grab frame — retrying …")
                time.sleep(0.5)
                continue

            frame_counter += 1

            # Detect
            detections = detect(frame)

            # Depth
            bboxes = [d["bbox"] for d in detections]
            depths = estimate_depth(frame, bboxes)

            for det, depth in zip(detections, depths):
                det.update(depth)
                label = det["label"]
                track_key = label  # simplified tracking by label

                first_seen = track_key not in tracked
                prev_distance = tracked.get(track_key, {}).get("distance_relative")

                if should_announce(
                    track_id=hash(track_key) % 100000,
                    label=label,
                    new_distance=det.get("distance_relative"),
                    prev_distance=prev_distance,
                    first_seen=first_seen,
                    cooldown=cooldown,
                ):
                    text = format_announcement(
                        label=label,
                        distance_relative=det.get("distance_relative"),
                        distance_m=det.get("distance_m"),
                        uncertainty=det.get("uncertainty", "high"),
                        relative_position=det.get("relative_position", "center"),
                        verbosity=verbosity,
                    )
                    print(f"  🔊 {text}")
                    if tts_engine:
                        tts_engine.speak(text)

                    cooldown.mark_announced(hash(track_key) % 100000)

                tracked[track_key] = {
                    "distance_relative": det.get("distance_relative"),
                }

            # Draw detections on frame for visual feedback
            for det in detections:
                x, y, w, h = det["bbox"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 230, 118), 2)

                # Label with confidence and distance
                label_text = f"{det['label']} {det['confidence']:.0%}"
                dist = det.get("distance_relative")
                if dist is not None and dist > 0:
                    label_text += f" [{dist:.2f}]"

                cv2.putText(
                    frame,
                    label_text,
                    (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 230, 118),
                    1,
                )

            # FPS counter
            elapsed = time.time() - t0
            fps = 1.0 / elapsed if elapsed > 0 else 0
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("VisionAssist — Raspberry Pi", frame)

            # Quit on 'q'
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            # Maintain target FPS
            elapsed = time.time() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)

    except KeyboardInterrupt:
        print("\n[VisionAssist] Stopped by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
