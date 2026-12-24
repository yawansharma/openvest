# Architecture in ten minutes

This is the short tour. Every stage, parameter and reason is in [PIPELINE.md](PIPELINE.md); this page tells you where to look.

## The three things OpenVest is

1. **A live vest** that runs on a Raspberry Pi 5 (`nav/`).
2. **A recorder and review tool** that saves every decision the vest makes, so a walk can be replayed later (`nav/recorder.py`, `nav/review.py`).
3. **An offline lab** on a bigger computer that re-runs those walks with better (slower) depth models and renders videos (`tools/`).

All three share the same decision code, so "what the lab says the vest would do" is the same logic the vest runs.

## Live data flow

```mermaid
flowchart TD
    subgraph Capture
      CL[Left camera<br/>656x492] --> RECT
      CR[Right camera] --> RECT[Rectify<br/>calibration/stereo_calib.npz]
    end
    RECT --> DEPTH[Stereo depth<br/>nav/depth.py]
    DEPTH -->|optional| FUS[Fuse with neural relative depth<br/>nav/reldepth.py, nav/neuralgate.py]
    FUS --> GEO
    DEPTH --> GEO[Geometry: ahead / sideways / height<br/>nav/hazards.py Geometry.project]
    GEO --> FLOOR[Floor and levelling<br/>nav/floor.py]
    GEO --> OBS[Obstacle regions and cues<br/>nav/hazards.py]
    FLOOR --> HAZ[Steps, drops, stairs]
    RECT --> DET[YOLOv8s on Hailo-8<br/>nav/detector.py, display only]
    OBS --> ARB[Arbiter<br/>nav/arbiter.py]
    HAZ --> ARB
    ARB -->|JSON lines on stdin| AUD[Audio daemon, separate process<br/>nav/audio_daemon.py + nav/sound.py]
    AUD --> BT[Bluetooth earbuds]
    WD[Watchdog thread<br/>nav/app.py] --> ARB
    APP[Web server :8080<br/>nav/app.py] --- REC[Recorder<br/>nav/recorder.py]
```

| Stage | File | One-line job |
|---|---|---|
| Capture | `nav/app.py` | Two cameras, rotated 180° in software; left = camera 1, right = camera 0. |
| Rectify | `nav/depth.py` | Make left and right pictures line up row by row. |
| Depth | `nav/depthpro.py`, `nav/depthfix.py`, `nav/depth.py` | Live depth source is Depth Pro 2 Small on the Hailo-8 (`DP2_START=1`); RAFT-Stereo can be switched back on from the dashboard; `depth.py` holds the SGBM matching, invalid-pixel rules, temporal filter. **Never edited casually:** its checksum versions the offline depth caches. |
| Geometry | `nav/hazards.py` | Depth pixel → metres ahead, sideways, and height above the floor. Also drops pixels that have no right-image partner (see [the edge fix](EVALUATION.md#the-left-edge-blind-strip)). |
| Floor | `nav/floor.py` | RANSAC floor plane, camera tilt and height. |
| Obstacles | `nav/hazards.py` | Big, solid, compact blobs inside the lane become cues (kind, direction, distance, severity). |
| Detector | `nav/detector.py` | YOLOv8s on the Hailo-8, labels for display. Does not decide sounds. |
| Arbiter | `nav/arbiter.py` | Confirm over several frames, rank, hysteresis, at most one sound. |
| Audio | `nav/audio_daemon.py`, `nav/sound.py` | Own process. Cues expire after 0.8 s so a stalled main process cannot leave a stale beep. |
| Watchdog | `nav/app.py` | Vision, depth, power, heat, speed, helper health → spoken warning and pulse. |
| Review | `nav/review.py` | Serves the `/review` and `/comparison` pages. |

## Process model

- **`nav.app`** (systemd service `nav`): capture, depth, decisions, web server.
- **`nav.audio_daemon`**: separate process, reads JSON lines, writes 48 kHz stereo to PipeWire. If it dies, the whole service exits and systemd restarts it, so there is no silent-but-running state.
- **Hailo-8 chip**: shared by the detector and optional neural depth.

## Design rules that shape the code

1. **Fail loudly.** A broken camera, depth, power or temperature produces a spoken warning and a pulse, never silence.
2. **Silence is a promise.** Quiet may only mean "I can see and nothing is in your way".
3. **One sound at a time.** The arbiter ranks cues; the wearer hears the most urgent one.
4. **A wrong shift can only look nearer.** Corrections that might be wrong are designed to cause a false alarm rather than hide an obstacle.
5. **Everything is replayable.** Each recorded frame stores the decision, the cues and the exposure, so any change can be tested on saved walks.

## Where to go next

- Change what makes a beep → [PIPELINE.md §9](PIPELINE.md#9-stage-6--obstacle-extraction)
- Change how it sounds → [AUDIO.md](AUDIO.md)
- Try another depth model → [OFFLINE_TOOLS.md](OFFLINE_TOOLS.md)
- Judge whether a change helped → [EVALUATION.md](EVALUATION.md)
