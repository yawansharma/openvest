# navigation
Stereo depth on Raspberry Pi 5 with two IMX219 cameras.

## Provision a new Pi
    ./scripts/run_all.sh && sudo reboot
    ./scripts/02_verify_cameras.sh

Every system change made during development is recorded in CHANGELOG.md and
reproduced by an idempotent script in scripts/. Calibration scripts will go in calibration/.


## Documentation
- `docs/PIPELINE.md` — **detailed reference of every pipeline stage** (algorithms, parameters and why, failure modes, design decisions)
- `docs/SETUP.md` — set up a new Raspberry Pi like the reference one
- `docs/PROJECT_REPORT.md` — summary of results and experiments
- `docs/MOUNTING.md`, `docs/POWER.md` — mounting/tilt and power notes
- `CHANGELOG.md` — chronological detail

## Quick start on a new Raspberry Pi
`git clone <repo> ~/navigation && cd ~/navigation && git checkout navigation-prototype && ./scripts/setup.sh`, then reboot. Full guide: `docs/SETUP.md`.
