# VisionAssist — Raspberry Pi Edition

**Real-time AI-powered vision assistance for visually impaired and blind users.**

Runs entirely on a Raspberry Pi with a USB camera — detects objects, estimates distance, and announces findings via speech through the Pi's audio output.

![Architecture](https://img.shields.io/badge/Platform-Raspberry_Pi-C51A4A?style=flat&logo=raspberrypi) ![Docker](https://img.shields.io/badge/Container-Docker-2496ED?style=flat&logo=docker) ![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python)

## Features

- **YOLO Object Detection** — 80 COCO classes (170 with extended labels)
- **Monocular Depth Estimation** — MiDaS-based relative distance
- **Object Tracking** — Cooldown-based announcements (no spam)
- **Speech (pyttsx3 + espeak)** — Spoken announcements through Pi audio
- **OpenCV Live View** — Real-time bounding-box overlay on HDMI display

## Hardware Requirements

| Component | Minimum | Recommended |
|---|---|---|
| **Board** | Raspberry Pi 4 (4GB) | Raspberry Pi 5 (8GB) |
| **Camera** | USB webcam | Any V4L2-compatible camera |
| **Display** | HDMI monitor | Any HDMI display |
| **Audio** | 3.5mm jack / HDMI | USB speaker |
| **Storage** | 16GB SD card | 32GB+ SD card |
| **OS** | Pi OS Desktop (Bookworm) | Pi OS Desktop (64-bit) |

## Quick Start

```bash
# 1. Install Docker (if not already)
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
# Log out and back in after this

# 2. Clone & run
git clone https://github.com/<your-username>/c-smart.git
cd c-smart
chmod +x run.sh
./run.sh
```

The first run builds the Docker image (~15–30 min on Pi 4, downloads ~2GB).  
Subsequent runs start in seconds.

Press **`q`** in the OpenCV window to quit.

## Configuration

Edit `offline/local_config.yaml` to tune performance:

```yaml
model_path: "models/yolo11n.pt"
inference_resolution: 320    # Lower = faster, less accurate
target_fps: 1                # Increase if Pi 5 handles it
cooldown_seconds: 8          # Min seconds between re-announcing same object
verbosity: normal            # brief | normal | verbose
tts_mode: pyttsx3            # Speech engine
```

## Troubleshooting

| Problem | Fix |
|---|---|
| **No camera detected** | Plug in USB webcam, check `ls /dev/video*` |
| **No OpenCV window** | Ensure Pi OS Desktop (not Lite), check HDMI cable |
| **No audio** | Run `aplay -l` to verify audio device, check volume with `alsamixer` |
| **Very slow** | Set `target_fps: 1` and `inference_resolution: 256` in config |
| **Out of memory** | Use Pi 4 (4GB+), or disable depth: set `DEPTH_MODE=none` in docker-compose.yml |
| **Docker permission denied** | Run `sudo usermod -aG docker $USER`, then log out/in |

## Project Structure

```
c-smart/
├── run.sh                   # ← Start here! Plug-and-play launcher
├── Dockerfile               # ARM64 Docker image (Pi-optimized)
├── docker-compose.yml       # Camera + display + audio passthrough
├── requirements.txt         # Python dependencies
├── offline/
│   ├── run_local.py         # Main application entry point
│   └── local_config.yaml    # Runtime configuration
├── server/                  # Core ML/CV modules
│   ├── config.py            # Settings (env vars + .env)
│   ├── depth/               # MiDaS monocular depth estimation
│   ├── inference/           # YOLO object detection
│   ├── tracking/            # Object tracking + cooldown
│   ├── tts/                 # pyttsx3 text-to-speech
│   └── utils/               # Logging, image utils, privacy
├── scripts/
│   └── download_models.py   # YOLO weight downloader
└── models/
    └── metadata/            # Model config files
```

## License

MIT
