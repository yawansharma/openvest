<div align="center">

# OpenVest

**A wearable navigation vest for blind and low-vision people, built from a Raspberry Pi 5, two cheap cameras and a Hailo-8 AI chip.**
It looks at the path ahead and tells the wearer, through earbuds, where an obstacle is: a short beep that sits in the left ear, both ears or the right ear, and gets higher and louder as the obstacle gets closer.

<img src="docs/media/hero.gif" alt="Walk through a covered walkway: camera, obstacle detection, depth map" width="860">

<sub>Left: what the camera sees. Middle: what the vest decides (red = makes a sound, yellow = seen but ignored). Right: stereo depth (red = near, blue = far). Bottom: what the wearer hears. This clip is silent; the full clips with sound are linked below.</sub>

![status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange)
![platform: Raspberry Pi 5](https://img.shields.io/badge/platform-Raspberry%20Pi%205-c51a4a)
![NPU: Hailo-8](https://img.shields.io/badge/NPU-Hailo--8-blue)
![python 3](https://img.shields.io/badge/python-3-3776ab)
![safety: not a mobility aid](https://img.shields.io/badge/safety-NOT%20a%20cane%20replacement-red)

[Demo videos](#demo) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Documentation](docs/README.md) · [Safety](SAFETY.md) · [Contributing](CONTRIBUTING.md) · [FAQ](docs/FAQ.md)

</div>

---

> [!CAUTION]
> **OpenVest is an unfinished research prototype. It must not replace a white cane or a guide dog, and nobody should rely on it to stay safe.** It has not been tested with blind users, and its beeps have never been judged by ear on the real earbuds. Please read [SAFETY.md](SAFETY.md) before you wear or build anything.

## Why this project exists

A white cane finds what is at ground level within arm's reach. It does not tell you about the open cupboard door at head height, or the railing that starts a metre to your left. Cameras can. But a wearable that talks all the time is tiring and hard to trust.

OpenVest is an attempt at the opposite design:

- **Silence means "I can see, and nothing is in your way."** It does not mean "I stopped working". If the cameras, depth, power or temperature go wrong, the vest says so out loud (and keeps pulsing) instead of going quiet.
- **Beeps, not sentences.** An obstacle in your lane is one beep at a time. Direction is *where the sound is* (left earbud, both, right earbud). Distance is *how high and how loud* it is. A few short spoken phrases exist for system problems.
- **Cheap, open and inspectable.** About the cost of a Raspberry Pi, an AI HAT and a stereo camera board. Every decision the vest makes is logged and can be replayed offline, frame by frame.

## Demo

All clips below were recorded with the vest, then re-run offline through the vest's own decision code and audio engine on a 20-core PC (the Pi does not run these depth models in real time). **Turn the sound on.** There is no ground truth for these walks, so they show *how the system behaves*, not how accurate it is.

| Clip | What it shows |
|---|---|
| [Outdoor walk, RAFT-Stereo depth](docs/media/demo_walk-2-outside_raft.mp4) (20 s) | A covered walkway. The depth model is RAFT-Stereo. |
| [Same walk, Fast-FoundationStereo depth](docs/media/demo_walk-2-outside_ffs.mp4) | Same frames, a different depth network. Compare when each one beeps. |
| [Same walk, RAFT + Depth Anything V2](docs/media/demo_walk-2-outside_raft_plus_dav2.mp4) | A beep only if RAFT *and* a second, single-camera depth network both say the thing is near. |
| [Indoor corridor, obstacles on the left](docs/media/demo_walk-1-left_raft.mp4) (20 s) | Beeps move to the left earbud as the obstacle passes on the left. |

The clips are short, downscaled cuts of the recordings. They contain no identifiable people.

## How it works

```mermaid
flowchart LR
    L[Left camera] --> R[Rectify]
    Rt[Right camera] --> R
    R --> D[Stereo depth<br/>pixels to metres]
    D --> G[Geometry:<br/>floor, height, sideways]
    G --> O[Obstacle finder<br/>solid blobs in your lane]
    R --> N[Object detector<br/>on Hailo-8<br/>for display]
    O --> A[Arbiter:<br/>confirm, rank, at most<br/>one sound]
    A --> S[Audio engine<br/>spatial beeps]
    S --> E[Bluetooth earbuds]
    W[Watchdog: vision, depth,<br/>power, heat, speed] -->|warning pulse and speech| S
```

1. **Two cameras, 6 cm apart** (Waveshare IMX219-83). The same object appears a little shifted between the left and right picture; the shift (disparity) gives the distance: `depth = focal length × baseline / disparity`.
2. **Depth** comes from **Depth Pro 2 Small on the Hailo-8** (since 2026-12-23): a one-camera depth network, retrained for the chip, about 14 pictures per second on the chip. It has not been tested on a walk, and its distances have not been checked against true distance. A dashboard button switches back to stereo **RAFT-Stereo** (about 2 frames per second), where the shift between the two pictures gives the distance: `depth = focal length × baseline / disparity`. OpenCV SGBM is also still in the code. See [the paper](paper/depthpro2_hailo/main.pdf).
3. **Geometry** converts each depth pixel into "how far ahead, how far left/right, how high above the floor".
4. **The obstacle finder** keeps only big, solid, compact blobs that stand up from the floor inside a lane about 1.2 m wide and 1 m long. Thin streaks and speckle (typical stereo mistakes) are rejected.
5. **The arbiter** requires a cue to persist for a few frames, ranks cues, and lets **one** sound play.
6. **The audio engine** renders the beep: pitch 500 → 1500 Hz and louder as the obstacle gets closer, snapped to left earbud / both / right earbud. See [docs/AUDIO.md](docs/AUDIO.md).
7. **A watchdog** checks that vision, depth, power, temperature and frame rate are healthy, and speaks up if not.

<div align="center">
<img src="docs/media/sound_design.png" alt="Beep pitch and loudness against distance, and how direction is rendered" width="900">
</div>

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (overview with diagrams) and [docs/PIPELINE.md](docs/PIPELINE.md) (every stage, every parameter, and why).

## What is in the box

| | |
|---|---|
| **Live vest** (`nav/`) | Capture, rectification, stereo depth, floor and levelling, obstacle and floor-hazard cues (steps, drops), YOLOv8s object labels on the Hailo-8, arbiter, spatial audio, watchdogs, recorder. Runs as a systemd service. |
| **Web interfaces** (port 8080) | `/` live dashboard · `/record` record and replay walks · `/calibrate` stereo calibration · `/level` camera levelling · `/review` mark frames right or wrong · `/comparison/` depth-model comparison pages. |
| **Offline lab** (`tools/`) | Replay recorded walks through the current code, run RAFT-Stereo / Fast-FoundationStereo / Depth Anything V2 on a bigger PC, render walk videos with the vest's own sound, build the review page. |
| **Experiments** (`tools/hailo_*`) | Attempts to compile RAFT-Stereo and Fast-FoundationStereo for the Hailo-8, with measurements of why that was hard. |
| **Set-up scripts** (`scripts/`) | Idempotent scripts that provision a fresh Pi: cameras, Hailo driver patch for kernel 6.18, service, Bluetooth audio. |

## Hardware

| Part | Notes |
|---|---|
| Raspberry Pi 5 (2 GB is enough) | Active cooler recommended. |
| Raspberry Pi AI HAT+ (Hailo-8, 26 TOPS) | Shared by the object detector (and optional neural depth). |
| Waveshare IMX219-83 stereo camera module | 60 mm baseline, f = 2.6 mm. Rolling shutter, no hardware sync. |
| Bluetooth earbuds | Stereo, so the left/right beeps mean something. |
| 5 V / 5 A USB-C supply or battery | **The supply matters.** A weak one caused undervoltage and reboots during development. See [docs/POWER.md](docs/POWER.md). |

Details, mounting height and tilt: [docs/HARDWARE.md](docs/HARDWARE.md), [docs/MOUNTING.md](docs/MOUNTING.md).

## Quick start

On a fresh Raspberry Pi OS (64-bit, kernel 6.18) with the cameras and HAT attached:

```bash
git clone https://github.com/yawansharma/openvest.git ~/navigation
cd ~/navigation && git checkout navigation-prototype
./scripts/setup.sh --earbuds "<your earbuds' Bluetooth name>"   # earbuds optional; put them in pairing mode first
sudo reboot
```

After the reboot the `nav` service starts by itself.

```bash
./scripts/02_verify_cameras.sh                    # both cameras detected and capturing
sudo systemctl stop nav && python3 -m nav.selftest ; sudo systemctl start nav
```

Then open `http://<pi-address>:8080` in a browser on the same network:

1. Stand on a flat, clear floor and open `/level`. Floor alerts stay off until the camera is levelled.
2. Open `/record` to record a walk and play it back.
3. Open `/review` to look at the frames where the vest beeped.

The repository includes the calibration of the reference camera rig (`calibration/stereo_calib.npz`). **If your cameras or baseline differ, recalibrate** (`/calibrate`, a printed checkerboard, about 30 pairs). Full guide: [docs/SETUP.md](docs/SETUP.md). The optional Depth Anything V2 model is fetched by `scripts/07_fetch_models.sh` (see [models/README.md](models/README.md)).

## The offline lab: compare depth models on your own walks

Recorded walks can be re-run offline through the same decision code and the same audio engine as the vest, using any depth source:

```bash
python3 -I tools/make_walk_videos.py <walk>      # one video per walk: camera | detection | depth, with the vest's beeps as audio
python3 -I tools/build_review_raft.py <walk>     # the /review page for that walk, one card per recorded frame
```

[docs/OFFLINE_TOOLS.md](docs/OFFLINE_TOOLS.md) explains the whole workflow, including how depth maps are produced and cached.

<div align="center">
<img src="docs/media/beep_share.png" alt="Share of frames with a beep for four depth-model variants on five walks" width="760">
</div>

> [!IMPORTANT]
> **These are counts, not accuracy.** Nobody has labelled every frame of these walks, and the existing labels are known to be inaccurate. The chart shows how often each variant makes the vest beep; it does not say which variant is right. Read [docs/EVALUATION.md](docs/EVALUATION.md) for how we look at the evidence, and what a proper test (tape-measured obstacles at 0.5 / 1 / 2 / 3 m) would need.

## A bug the review page found

On the review page, frames marked "prediction wrong" had something in common: the beep came from a strip of picture at the **left edge**. A pixel close to the left edge has its partner in the right image *outside* the picture, so the network has nothing to match and guesses "very near". The fix treats those pixels as "no value" (`Geometry.project` in `nav/hazards.py`).

<div align="center">
<img src="docs/media/edge_fix_before_after.jpg" alt="Three frames that beeped before the fix and are silent after" width="900">
</div>

Of 14 frames the user had marked wrong, 11 stopped beeping; over the five walks 111 beeping frames went silent and 21 started. The write-up is in [docs/EVALUATION.md](docs/EVALUATION.md#the-left-edge-blind-strip).

## Project status

| Works (on the reference rig) | Not yet |
|---|---|
| Camera bring-up, calibration, levelling | Testing with blind users |
| Stereo depth, obstacle and floor-hazard cues | Judging the sounds by ear on the real earbuds |
| Spatial beeps, speech, watchdogs | A walk test of the Depth Pro 2 depth source |
| Recorder, replay, review page, offline depth lab | A tape-measure accuracy test |
| 37 recorded walks, 5 with a short-shutter exposure cap | Far trees, glare and motion blur still cause false alarms |

See the [roadmap](docs/ROADMAP.md) and the honest list of [known limits](docs/PIPELINE.md#20-failure-modes-and-known-limits).

## Repository layout

```
nav/            the live vest: app.py (main loop, web UI), depth.py, hazards.py, arbiter.py, audio_daemon.py, sound.py, review.py ...
tools/          offline lab: replay, review builder, walk videos, depth-model runners, Hailo experiments
scripts/        idempotent set-up scripts for a new Pi (00-07, setup.sh)
calibration/    stereo calibration of the reference rig, calibration program, printable checkerboard
server/         plain camera web server used for calibration without the nav service
models/         where model files go (not stored in git)
docs/           documentation; docs/media has the demo clips and figures
```

## Documentation

| Read this | If you want to |
|---|---|
| [docs/README.md](docs/README.md) | find your way around all documents |
| [docs/SETUP.md](docs/SETUP.md) | build a vest |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | understand the system in ten minutes |
| [docs/AUDIO.md](docs/AUDIO.md) | understand or change the sounds |
| [docs/EVALUATION.md](docs/EVALUATION.md) | understand the evidence, and its limits |
| [docs/OFFLINE_TOOLS.md](docs/OFFLINE_TOOLS.md) | replay walks, compare depth models, make videos |
| [docs/PIPELINE.md](docs/PIPELINE.md) | change a stage (the full technical reference) |
| [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) | read the story and results so far |
| [docs/FAQ.md](docs/FAQ.md) | quick answers |
| [CHANGELOG.md](CHANGELOG.md) | see what changed and when |

## Contributing

Contributions are welcome, especially from blind and low-vision people, orientation and mobility instructors, and anyone who can help run a proper accuracy test. Please read [CONTRIBUTING.md](CONTRIBUTING.md). Good first areas: a tape-measure test rig, labelling tools, audio design, and making the live frame rate higher.

## Safety and honesty

- This is **not** a medical or mobility device and has no safety certification.
- Numbers in this repository are counts and comparisons, never claims of accuracy, unless a document says it measured against tape-measured distances.
- If you find a way the vest can fail silently, that is the most valuable bug report you can send. See [SAFETY.md](SAFETY.md).

## License

No license has been chosen yet, which means that by default all rights are reserved. The maintainers need to pick one before others can legally reuse the code. Third-party models and weights used by the offline tools (RAFT-Stereo, Fast-FoundationStereo, Depth Anything V2, YOLOv8, FastSAM, ...) each have their own licenses and are not included in this repository.
