"""
Download YOLO model weights from Ultralytics GitHub CDN.

Downloads yolo11n.pt to the models/ directory.
Uses requests library (standard) or urllib as fallback.

Usage:
    python scripts/download_models.py
"""

import os
import sys
import urllib.request

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODELS = {
    "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
}


def download_with_progress(url: str, dest: str) -> None:
    """Download a file from URL to dest with a progress bar."""
    print(f"  Downloading: {url}")
    print(f"  Destination: {dest}")

    def _reporthook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(downloaded / total_size * 100, 100)
            mb_down = downloaded / 1_048_576
            mb_total = total_size / 1_048_576
            print(f"\r  Progress: {pct:5.1f}%  ({mb_down:.1f}/{mb_total:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=_reporthook)
    print()  # newline after progress


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    for filename, url in MODELS.items():
        dest = os.path.join(MODEL_DIR, filename)
        if os.path.isfile(dest):
            size_mb = os.path.getsize(dest) / 1_048_576
            print(f"[OK] {filename} already present ({size_mb:.1f} MB) — skipping.")
            continue

        print(f"\n[DOWNLOAD] {filename}")
        try:
            download_with_progress(url, dest)
            size_mb = os.path.getsize(dest) / 1_048_576
            print(f"[OK] {filename} saved ({size_mb:.1f} MB)")
        except Exception as exc:
            print(f"[ERROR] Failed to download {filename}: {exc}")
            # Try via requests as fallback
            try:
                import requests
                print("  Retrying with requests …")
                resp = requests.get(url, stream=True, timeout=120)
                resp.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=8192):
                        f.write(chunk)
                size_mb = os.path.getsize(dest) / 1_048_576
                print(f"[OK] {filename} saved ({size_mb:.1f} MB)")
            except Exception as exc2:
                print(f"[FATAL] Could not download {filename}: {exc2}")
                sys.exit(1)

    print("\nAll models ready.")


if __name__ == "__main__":
    main()
