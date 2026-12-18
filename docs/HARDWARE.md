# Hardware

The reference build. Other parts can work, but the calibration, camera order and mount settings then have to be redone.

| Part | Details | Why |
|---|---|---|
| **Raspberry Pi 5** | 2 GB RAM is enough (4 cores). Raspberry Pi OS 64-bit, kernel 6.18. Active cooler recommended. | Runs capture, stereo matching, decisions, audio and the web interface. |
| **Raspberry Pi AI HAT+** | Hailo-8, 26 TOPS, PCIe Gen3 x1, HailoRT 4.23.0 | Object labels (YOLOv8s) and the optional depth-fusion check. The kernel driver needed a small patch for kernel 6.18 (`scripts/04_setup_hailo.sh`). |
| **Waveshare IMX219-83 stereo camera** | Two IMX219 sensors, 60 mm baseline, f = 2.6 mm (about 537 px at 656×492), rolling shutter, not hardware-synchronised. | The depth source. Specs in [camera_specs.md](camera_specs.md). |
| **Bluetooth earbuds** | Any stereo pair; paired with `scripts/06_pair_bluetooth_audio.sh`. | The only output. Left and right must be correct. |
| **Power** | 5 V / 5 A USB-C supply, or a battery pack behind a good 5 V converter. | See [POWER.md](POWER.md): the full vest draws about 5 W measured at the PMIC (about 6.5–7.5 W estimated at the 5 V input). |

## Camera order and orientation

The cameras are mounted upright side by side and rotated 180° in software. **Left = camera 1, right = camera 0** (`CAM_FLIP`, `CAM_LEFT`, `CAM_RIGHT` in `calibration/config.py`). If rectified left and right rows do not line up (median row error ≈ 0 px on the dashboard), the order or the calibration is wrong.

## Mounting

Chest height (about 1.3 m) with a downward tilt of 15–20° so the floor is visible from about 1.4 m. Then stand on a clear, textured floor and open `/level`. Details: [MOUNTING.md](MOUNTING.md).

## What is not in the build

No IMU, no global shutter, no hardware camera sync, no LiDAR. These are on the [roadmap](ROADMAP.md).

## Calibration

`calibration/stereo_calib.npz` belongs to the reference rig. For another rig, print `calibration/checkerboard_9x6_25mm.pdf` at 100 % scale, **measure a printed square** and set `SQUARE_MM`, capture about 30 pairs across the frame at `/calibrate`, then run `python3 calibration/calibrate.py`.
