# Setting up a new Raspberry Pi like the reference vest Pi

## Hardware
Raspberry Pi 5 (2 GB is enough), Raspberry Pi AI HAT+ (Hailo-8), two IMX219 cameras on CAM0/CAM1 (60 mm baseline, mounted upright side by side, rotated 180 deg in software), active cooler, a good 5 V / 5 A USB-C supply (the Pi warns "Low power supply" and the kernel logs undervoltage under load if the supply sags), Bluetooth earbuds. OS: Raspberry Pi OS (64-bit) with kernel 6.18.

## Quick start
    git clone git@github.com:yawansharma/openvest.git ~/navigation
    cd ~/navigation && git checkout navigation-prototype
    ./scripts/setup.sh --earbuds "<earbud name>"    # earbuds optional; put them in pairing mode first
    sudo reboot
After the reboot the `nav` service starts by itself. Then:

    ./scripts/02_verify_cameras.sh                  # both cameras detected + capture
    sudo systemctl stop nav && python3 -m nav.selftest ; sudo systemctl start nav
Open `http://<hostname>.local:8080` (dashboard), then `/level` while standing on a flat clear floor (floor alerts stay off until levelled), `/record` to record walks.

## What the script does (scripts/)
| Script | Purpose |
|---|---|
| 00_install_deps.sh | apt: opencv, numpy, picamera2, rpicam-apps, i2c/v4l tools |
| 01_setup_cameras.sh | config.txt: `camera_auto_detect=0`, `dtoverlay=imx219,cam0` + `dtoverlay=imx219` (idempotent, backs up once) |
| 04_setup_hailo.sh | `hailo-all`, builds the patched `hailo_pci` driver for kernel 6.18 (re-run after every kernel update) |
| 05_install_nav_service.sh | installs `nav.service` for the current user/uid, enables it at boot |
| 06_pair_bluetooth_audio.sh | pair/trust/connect earbuds, enable PipeWire at boot |
| 07_fetch_models.sh | downloads the optional Depth Anything V2 HEF (checksum verified) |
| 03_install_camera_server.sh | optional plain camera web server (used for calibration without the nav service) |

## Calibration
`calibration/stereo_calib.npz` is the calibration of the REFERENCE camera rig and is included, so a Pi with the same rig and mounting works immediately. **If your cameras/baseline differ, recalibrate**: `sudo systemctl stop nav` is not needed — open `http://<host>:8080/calibrate` (a 9x6 board, 25 mm squares, `calibration/checkerboard_9x6_25mm.pdf`), capture ~30 pairs covering the 3x3 coverage map, then run `python3 calibration/calibrate.py`. Camera order/rotation are fixed by `CAM_FLIP`, `CAM_LEFT`, `CAM_RIGHT` (defaults 1, 1, 0); verify with `tools` replay or the dashboard (rows must align: median row error ~0 px).

## Run-time controls
Dashboard buttons: Mute, Speech level, **Depth: raw stereo / FUSION**, Level camera. `/record` records/plays/deletes walks (scenario tag only). `GET /depthmode?m=raw|fusion`.

## Evaluate a change
Record walks in `/record`, then `python3 tools/autolabel.py captures/walks/<walk>` and `tools/evalall.sh` (frame-level false alarms / missed obstacles). Acceptance rule: missed obstacle frames must stay 0.

## Known setup pitfalls
- `Low power supply` warning / undervoltage in `dmesg`: replace the supply/cable before trusting any timing or stability result.
- `No camera number 1 found`: reseat the CSI ribbon cable (check `rpicam-hello --list-cameras`).
- Earbuds do not reconnect automatically after a reboot: run `bluetoothctl connect <mac>` (or scripts/06 again).
- `models/depth_anything_v2_vits.hef` missing: fusion is reported unavailable; everything else works.
- Recordings (`captures/`), the per-wearer `nav/mount.json` and logs are local data, not part of git.
