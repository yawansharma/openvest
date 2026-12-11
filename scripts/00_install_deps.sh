#!/usr/bin/env bash
# Install packages needed for stereo calibration. Needs sudo.
set -euo pipefail
sudo apt-get update
sudo apt-get install -y python3-opencv python3-numpy python3-picamera2 rpicam-apps i2c-tools v4l-utils
