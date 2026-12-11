# OpenVest navigation prototype (Raspberry Pi 5 + Hailo-8 + stereo IMX219)

Experimental obstacle / floor-hazard warning vest software, built following `OpenVest_Build_Guide.pdf`.
**Research prototype. Not a medical or certified assistive device. It must never replace a white cane or guide dog.**
It has only been tried indoors, with sighted testers. See `docs/OPENVEST_PLAN.md` for what is done, what is not, and what is untested.

## What it does
Stereo depth (SGBM on a Pi 5) + YOLOv8s on the Hailo NPU -> obstacle zones, object callouts, steps/drops/stairs (after self-levelling),
spatial hazard sounds (guide ch.9: obstacle beeps, drop/head-height chirps, stereo-positioned, one mixed low-latency PipeWire stream; words only for system messages, optional sparse speech), fail-safe messages ("Vision lost", "Depth unreliable", heat/power warnings).

## Live evaluation dashboard
`http://<pi>.local:8080` shows the raw cameras, depth map, decision overlay, zone distances vs thresholds, top-down view, active sounds, a decision/command log, per-stage timings and test buttons for every sound.
`python3 tools/pmic_sample.py SECONDS` samples power (see `docs/POWER.md`).

## Set up a new Pi 5
    ./scripts/run_all.sh && sudo reboot            # packages + camera overlays
    ./scripts/04_setup_hailo.sh                    # Hailo driver patched for kernel 6.18 (see CHANGELOG.md)
    ./scripts/06_pair_bluetooth_audio.sh "My Buds" # optional
    # calibrate (stop nav, use camera-server's /calibrate page), then:  python3 calibration/calibrate.py
    ./scripts/05_install_nav_service.sh
    sudo systemctl stop nav; python3 -m nav.selftest; sudo systemctl start nav

Calibration results (`calibration/stereo_calib.npz`) and `nav/mount.json` (camera tilt/height from `/level`) are per-device and git-ignored.
`CHANGELOG.md` records every system change and the lessons learned (notably: never fork a process after the Hailo NPU is initialised).
