#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# VisionAssist — Raspberry Pi One-Shot Launcher
# 
# Usage:
#   git clone https://github.com/<you>/c-smart.git
#   cd c-smart
#   chmod +x run.sh
#   ./run.sh
#
# Prerequisites:
#   - Raspberry Pi 4/5 with Pi OS (Desktop, not Lite)
#   - Docker + Docker Compose installed
#   - USB webcam connected
#   - Display connected (HDMI)
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

banner() {
    echo -e "${CYAN}"
    echo "╔══════════════════════════════════════════════╗"
    echo "║       👁️  VisionAssist — Raspberry Pi       ║"
    echo "║    Real-time AI Vision Assistance System     ║"
    echo "╚══════════════════════════════════════════════╝"
    echo -e "${NC}"
}

info()  { echo -e "${GREEN}[INFO]${NC}  $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $1"; }
fail()  { echo -e "${RED}[FAIL]${NC}  $1"; exit 1; }

# ── Preflight checks ────────────────────────────────────────────────
preflight() {
    info "Running preflight checks …"

    # Docker
    if ! command -v docker &>/dev/null; then
        fail "Docker is not installed. Install with: curl -fsSL https://get.docker.com | sh"
    fi
    info "Docker found: $(docker --version)"

    # Docker Compose (v2 plugin or standalone)
    if docker compose version &>/dev/null; then
        COMPOSE="docker compose"
    elif command -v docker-compose &>/dev/null; then
        COMPOSE="docker-compose"
    else
        fail "Docker Compose not found. Install with: sudo apt install docker-compose-plugin"
    fi
    info "Compose found: $($COMPOSE version 2>/dev/null || echo 'ok')"

    # Camera
    if [ -e /dev/video0 ]; then
        info "Camera detected at /dev/video0"
    else
        warn "No camera at /dev/video0 — plug in a USB webcam before continuing"
        read -rp "Press Enter to continue anyway, or Ctrl+C to abort … "
    fi

    # Display
    if [ -z "${DISPLAY:-}" ]; then
        export DISPLAY=:0
        warn "DISPLAY was not set — defaulting to :0"
    fi
    info "Display: $DISPLAY"
}

# ── X11 access for Docker ───────────────────────────────────────────
setup_x11() {
    info "Allowing Docker to access the X11 display …"
    xhost +local:docker 2>/dev/null || warn "xhost not available — OpenCV window may not appear"
}

cleanup_x11() {
    xhost -local:docker 2>/dev/null || true
}

# ── Build & Run ─────────────────────────────────────────────────────
build_and_run() {
    info "Building Docker image (first run may take 15–30 minutes) …"
    $COMPOSE build

    info "Starting VisionAssist …"
    echo ""
    echo -e "${CYAN}  Press 'q' in the OpenCV window to quit${NC}"
    echo ""
    $COMPOSE up
}

# ── Main ────────────────────────────────────────────────────────────
main() {
    banner
    preflight
    setup_x11

    # Ensure X11 permissions are revoked on exit
    trap cleanup_x11 EXIT

    build_and_run

    info "VisionAssist stopped. Goodbye!"
}

main "$@"
