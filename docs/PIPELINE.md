# OpenVest navigation prototype — pipeline reference

This document explains **every stage** of the real-time pipeline: what it computes, the algorithm, the parameters and *why they have these values*, how it fails, and where it lives in the code. It is meant to let a new engineer understand or change any stage without reading the whole code base first.

> **Status and safety.** This is a research prototype. It must **not** replace a cane or a guide dog. The real-time path is designed to *fail loudly*: if vision, depth, power or temperature degrade, the wearer is told (speech + a distinctive pulse) instead of the system going quiet. "Quiet" must only ever mean "I can see, and nothing is in your way".

Contents
1. [Big picture](#1-big-picture)
2. [Process and thread model](#2-process-and-thread-model)
3. [Stage 1 — Capture](#3-stage-1--capture)
4. [Stage 2 — Calibration and rectification](#4-stage-2--calibration-and-rectification)
5. [Stage 3 — Stereo depth](#5-stage-3--stereo-depth)
6. [Stage 3b — Optional neural fusion](#6-stage-3b--optional-neural-depth-fusion)
7. [Stage 4 — Geometry (pixels to metres)](#7-stage-4--geometry-pixels-to-metres)
8. [Stage 5 — Camera levelling](#8-stage-5--camera-levelling)
9. [Stage 6 — Obstacle extraction](#9-stage-6--obstacle-extraction)
10. [Stage 7 — Floor hazards](#10-stage-7--floor-hazards-steps-stairs-drops)
11. [Stage 8 — Un-levelled guard](#11-stage-8--un-levelled-guard)
12. [Stage 9 — Object detection on the NPU](#12-stage-9--object-detection-on-the-npu)
13. [Stage 10 — Decision: gate, steer, arbiter](#13-stage-10--decision-gate-steer-arbiter)
14. [Stage 11 — Sound and speech](#14-stage-11--sound-and-speech)
15. [Stage 12 — Watchdogs and fail-safes](#15-stage-12--watchdogs-and-fail-safes)
16. [Web interfaces](#16-web-interfaces)
17. [Recording, labelling and evaluation](#17-recording-labelling-and-evaluation)
18. [Timing budget](#18-timing-budget)
19. [Parameter reference](#19-parameter-reference)
20. [Failure modes and known limits](#20-failure-modes-and-known-limits)
21. [Design decisions log](#21-design-decisions-log)
22. RAFT-Stereo on the Hailo-8 - 23. Fast-FoundationStereo on the Hailo-8 - 24. Walk depth videos - 25. Blur hold test - 26. Exposure cap
27. Sideways-shift fix and smoothing - 28. Full-size matching and RAFT live button - 29. /comparison page family - 30. Newer walks with exposure cap
31. Matcher and segmentation survey - 32. Review pages and reference labels - 33. Hailo-10H note
34. Walk guidance videos - 35. Left-edge blind strip fix - 36. Live vest on RAFT-Stereo
37. Depth Pro 2 preparation - 38. Depth Pro 2 on the chip and live

---

## 1. Big picture

```
 left cam ─┐                                            ┌────────────► left/right/overlay/depth panels (web)
           ├─► rectify ─► SGBM stereo ─► disparity ─► depth (m) ─► project to F,X,height ──┐
 right cam ┘      │           ▲   │                                                         │
                  │           │   └─(optional) fuse with neural relative depth (NPU) ◄─ rectified left
                  │      temporal filter                                                    ▼
                  │                                   floor RANSAC / levelling ─► obstacle candidates (blobs, solid-mass test)
                  │                                   floor profile (step/drop/stairs)      │
                  └─► rectified left ─► YOLOv8s (NPU) ─► labelled boxes (+ distance)        ▼
                                          (display only)                        cues (kind, azimuth, distance, severity)
                                                                                           │
                              un-levelled guard ◄──────────────────────────────────────────┤
                                                                                           ▼
                                                              Gate ─► Steer ─► Arbiter (confirm, hysteresis, rank, ≤1 sound)
                                                                                           │
                                                          audio cues + sparse speech ──► audio daemon (separate process) ─► Bluetooth earbuds
 watchdog thread: vision / depth quality / temperature / power / fps / helper health ─► system pulse + speech
```

The vest converts two camera images into **at most one continuing sound plus rare short phrases**. The design target is minimum cognitive load: silence when the path is clear, one beep stream (left earbud / both / right earbud) for the most urgent obstacle in the walking corridor, and a spoken "move left/right" instruction when a side step is needed.

## 2. Process and thread model

| Unit | File | Role |
|---|---|---|
| Main process `python3 -m nav.app` (systemd service `nav`) | `nav/app.py` | owns cameras and the Hailo NPU; all perception and decisions |
| `capture_loop` thread | app.py | grabs the lores frame pair, publishes to a single-slot mailbox |
| `pipeline()` (main thread) | app.py | depth → geometry → cues → arbiter → audio message; the **safety loop** |
| `detect_loop` thread | app.py | runs YOLOv8s on the latest rectified left image (≤1 frame old) |
| `render_loop` thread (nice 19) | app.py | draws dashboard panels only for panels somebody is polling |
| `watchdog` thread | app.py | 5 Hz health checks, reads only `/sys` files |
| HTTP server threads | app.py | dashboard, recorder, calibration, JSON status |
| Recorder writer thread (nice 19) | `nav/recorder.py` | JPEG-encodes and writes frames off the safety loop |
| **Audio daemon (separate process)** | `nav/audio_daemon.py` | mixes beeps + speech into one PipeWire stream |

Design rules that come from hard-won failures:

* **Never fork/exec from the main process after the Hailo NPU is initialised** — it hangs the NPU. This is why the audio engine is a separate process started *first* (`Speaker.__init__` spawns it before the NPU, see `nav/speech.py`), why `speech.py` does not respawn a dead helper (it `os._exit(3)`s so systemd restarts everything cleanly), and why the watchdog reads `/sys/class/hwmon` and `/sys/class/thermal` instead of calling `vcgencmd`.
* **Single-slot mailboxes (`Latest`)** between threads: a writer overwrites, a reader only gets *unseen* items. Queues would build up latency under load; with mailboxes the system drops frames instead of lagging.
* **Dashboard drawing never runs on the decision loop.** Panels are drawn in a lowest-priority thread, at most ~3 per second, and only for panels that someone is currently polling (`/snap/<name>` or `/stream/<name>`).
* **`os._exit` at shutdown**: interpreter teardown with picamera2/hailort loaded can crash and wedge the NPU. The pipeline logs its traceback first, then exits with a non-zero code so systemd restarts.
* **systemd** (`nav/nav.service`): `Restart=always`, `RestartSec=3`, `Nice=-5`, `KillMode=mixed`; waits for Bluetooth and the user session (needed for PipeWire).

## 3. Stage 1 — Capture

* **Sensors:** two Sony IMX219 (8 MP) modules on CAM0/CAM1 of the Pi 5, 60 mm baseline, mounted upright side by side. `/boot/firmware/config.txt` loads `dtoverlay=imx219,cam0` and `dtoverlay=imx219` with `camera_auto_detect=0` (`scripts/01_setup_cameras.sh`).
* **Streams per camera (`open_cams`)**: `main` 1640×1232 YUV420 (only used to grab full-resolution calibration pairs) and `lores` **656×492 RGB888** produced by the ISP. The lores stream is what everything uses: depth on the Pi CPU at 656×492 is the largest cost, and the ISP scales for free.
* **Orientation:** the sensors are physically upside down in the mount, so each camera is rotated 180° in the ISP (`Transform(hflip=True, vflip=True)`, env `CAM_FLIP`, default 1). Because of the mount, the **left** image comes from camera index 1 and the **right** from camera index 0 (`CAM_LEFT=1`, `CAM_RIGHT=0`). This matches the stored calibration exactly (verified: median row error 0.0 px; the other three combinations give 2–22 px errors or no output).
* **Frame rate:** requested 20 fps (`FPS`), real throughput is limited by depth (≈5 fps).
* **Auto exposure/gain/white balance** are left on and run **independently per camera** (see §20: this can make left/right brightness differ).
* **Covered-lens detection:** a frame with mean < 10 or std < 5 counts as bad; two consecutive bad frames suppress hazard sounds and raise the "vision lost" system alarm.

## 4. Stage 2 — Calibration and rectification

* **Procedure** (`/calibrate` page + `calibration/calibrate.py`): a 9×6 inner-corner chessboard, 25 mm squares (`calibration/checkerboard_9x6_25mm.pdf`). The page shows both live views with the detected board, captures a full-resolution pair only if `findChessboardCornersSB` finds the board in *both* images, shows a 3×3 coverage map (so poses cover the image), and supports undo. Pairs are stored in `captures/calib/`.
* **Model:** pinhole camera + 5-parameter radial/tangential distortion per camera; `cv2.stereoCalibrate` with `CALIB_USE_INTRINSIC_GUESS` after per-camera `calibrateCamera`. Reference rig result: **RMS 0.508 px, baseline 59.7 mm**, focal ≈ 1137 px at 1640×1232 (≈ 537 px at 656×492). Stored in `calibration/stereo_calib.npz` (+ `.yaml`).
* **Rectification (`StereoDepth.__init__`)**: the full-resolution intrinsics are scaled to the 656×492 working size (`S = diag(656/1640, 492/1232, 1)`), then `cv2.stereoRectify(..., CALIB_ZERO_DISPARITY, alpha=0)` and `initUndistortRectifyMap(..., CV_16SC2)`; each frame pair is `cv2.remap`ped with bilinear interpolation so that matching rows are horizontal epipolar lines and disparity is a pure horizontal shift. `alpha=0` crops to valid pixels (no black borders).
* **Derived constants:** `f = P1[0,0]` (537 px), principal point `(cx, cy)`, baseline `B = |T|` (0.0597 m). Depth is `z = f·B / d`.
* **When to recalibrate:** any change of baseline, lens, focus, or physically re-seating a camera. Software orientation changes need no recalibration if they reproduce the original image geometry.

## 5. Stage 3 — Stereo depth

Implemented in `nav/depth.py` (`StereoDepth`, `TemporalFilter`).

### 5.1 Matching
* **Algorithm:** OpenCV `StereoSGBM` (semi-global block matching), single-pass `SGBM` mode.
* **Parameters:** `numDisparities = 80`, `blockSize = 5`, `P1 = 8·5² = 200`, `P2 = 32·5² = 800` (smoothness penalties for ±1 and larger disparity jumps), `uniquenessRatio = 12`, `speckleWindowSize = 80`, `speckleRange = 2`, `disp12MaxDiff = 1` (left–right consistency check).
* **Search range → minimum distance:** with 80 disparities the nearest measurable surface is `f·B/(80−1) ≈ 0.406 m`. Anything closer cannot be matched and is *not* reported as an obstacle by this stage (see §20).
* **Reduced-resolution matching (default since the speed work, `STEREO_SCALE=0.5`; `1.0` = the old full-resolution path):** the rectified greys are halved (INTER_AREA), matched with 48 disparities (80·0.5 rounded up to a multiple of 16) in two parallel strips, the disparity is multiplied back to full-size pixel units, the temporal filter runs on the small grid (4× fewer pixels), and the map is upsampled with *normalised* bilinear interpolation (invalid pixels do not take part, so valid regions keep sharp borders; pixels with < 75 % valid support stay unknown). The pinned-at-the-limit and minimum-distance rules are unchanged (0.406 m). Cost: SGBM 75 ms → 11 ms, temporal filter 12 ms → 2 ms. Accuracy on the 8 walks: missed obstacle frames 0 (unchanged), false-alarm frames 14 → 27 (≈2 % of frames, mostly short runs on two blurred walks). Disparity resolution is coarser (a half-pixel step is a full pixel at full size), so far-range depth is a little noisier.
* **Matched band:** rows `0.12·H … 1.0·H` in the live service (the lower rows contain the floor, needed for levelling and floor hazards); the sky/ceiling strip above is skipped to save time.
* **Speed at full resolution (`STEREO_SCALE=1.0`, Pi 5 CPU):** the band is split into **two horizontal strips matched in parallel on two threads with a 12-row overlap** (measured 99 ms → 65 ms; 3–4 strips were slower).
* **Output:** disparity `/16` (SGBM fixed point), float32.

### 5.2 Invalidation (what is *not* trusted)
* `disp ≤ 1` px → NaN (infinity / no match).
* `disp ≥ max_disp − 3` px → NaN. **Disparity pinned at the search limit is a failed match, not a surface.** This was found on the first recorded walks: 22 % of "obstacle" readings were exactly the 0.4 m limit — failed matches on textureless or blurred regions. Invalidating them removed a large share of the phantom alarms.

### 5.3 Temporal filter (`TemporalFilter`)
Stereo noise is roughly constant in *disparity*, not in metres, so the filter works on disparity (alpha 0.4, hold 2 frames):
* if the new value agrees with the history (`|Δ| < max(0.75 px, 5 %)`) → recursive average (jitter ÷ ~2);
* a **moderate** change (`< max(1.5 px, 12 %)`) is real motion (walking toward something) and replaces the history immediately — no added delay for approaching obstacles;
* a **large** jump must be seen **twice in a row** (second sighting within `max(2 px, 15 %)`) before it replaces the history — one-frame mismatches (the main flicker source) are ignored;
* a pixel that becomes invalid keeps its last value for up to `hold = 2` frames (stops holes blinking), never longer.
The filter has no ego-motion compensation: it compares pixels at the same image position. During walking it therefore mostly passes real changes through (by design: delay is more dangerous than flicker); it is mainly effective when the view is steady.

### 5.4 Depth and expected accuracy
`z = f·B/d`. Depth noise grows with `z²`: `σ_z ≈ z²·σ_d/(f·B)`, with `f·B = 32.1 px·m`:

| distance | σ_z for σ_d = 0.3 px |
|---|---|
| 0.5 m | 2 mm |
| 1 m | 9 mm |
| 2 m | 3.7 cm |
| 3 m | 8 cm |
| 5 m | 23 cm |

Measured on a still clip with a chair at 1.0 m: nearest-distance standard deviation 1.1 cm; disparity noise 0.23 px raw, 0.16 px after the temporal filter.

## 6. Stage 3b — Optional neural depth fusion

*Off by default (`DEPTH_MODE=raw`).* Toggle at runtime: dashboard button "Depth: raw stereo / FUSION" or `GET /depthmode?m=raw|fusion`. Code: `nav/reldepth.py`, `StereoDepth.fuse`.

* **Idea:** a monocular network (Depth Anything V2 small, Hailo-8 HEF, 224×224 input, ~34 ms) gives a dense, hole-free, edge-coherent *relative* depth map with **no metric scale**. Stereo gives sparse, noisy but *metric* disparity. Fuse them: use the network for clean surfaces and the stereo to give them metres.
* **Steps (`fuse`)**:
  1. Resize the network output to the working size, crop to the matched band.
  2. **RANSAC affine fit** `disp ≈ a·rel + b` on a random sample of ≤ 6000 valid stereo pixels, 120 hypotheses, inlier tolerance `max(2.5 px, 22 %)`, inliers **weighted ×3 for near pixels** (disparity > 15 px) so the far wall does not dominate. Hysteresis: keep the previous (a,b) while it explains the data within 0.06 of the best score. Abort (return raw stereo) if the inlier score < 0.5 or the fit is degenerate.
  3. **Monotone curve:** the network is not linear in true disparity (least of all at close range), so a 16-bin piecewise-linear *monotone* curve `rel → disp` is built from the inlier stereo pixels (bin medians, ≥ 25 px per bin, `np.maximum.accumulate`), smoothed over time (0.6 old + 0.4 new).
  4. **Consistency:** a stereo pixel that disagrees with the surface (`> max(2.5 px, 22 %)`) is dropped … **unless** it belongs to a large connected disagreeing region (≥ 3000 px after a 5×5 close): large coherent masses are kept as measured, because real near obstacles are exactly what the network is least reliable on, and a missed near obstacle is the worst failure.
  5. **Local correction:** the surface is multiplied by a smooth ratio field (31×31 box-filtered `disp/surface` over agreeing pixels) so it follows the stereo's metric scale locally.
  6. **Output:** agreeing pixels = surface (blend 1.0); holes next to well-supported pixels (support > 0.25, 2 < disp < 76) are filled with the corrected surface; large kept masses are the raw stereo.
* **Fail-safes:** any exception, a timeout (> 1 s) of the network, or a weak fit reverts to plain stereo *for that frame*; a hard error also switches the mode back to raw and sets `fusion_error` (the dashboard button turns red). The network runs on a separate thread **in parallel with the CPU stereo matching**; both models share the Hailo-8 through the HailoRT model scheduler (one `VDevice` with `ROUND_ROBIN`; both together take ~60 ms vs 12 ms for YOLO alone).
* **Result (see §17):** zero missed obstacle frames on the 8 recorded walks, visually cleaner maps, but no reduction in false alarms (≈24 vs 14 frames) and no steadiness gain on a still clip, at +50 ms depth time (5.5 → 4.1 fps). Hence off by default.
* **Dashboard:** with fusion on, the *Raw stereo* and *Neural* panels show the two inputs next to the fused map.

## 7. Stage 4 — Geometry (pixels to metres)

`Geometry.project` (nav/hazards.py). For every pixel with depth `z`:

```
x_cam = (u − cx)/f · z          y_cam = (v − cy)/f · z          (camera: x right, y down, z forward)
F      = z·cosθ − y_cam·sinθ     forward distance along the walking direction
X      = x_cam                   lateral offset (right positive)
height = H_cam − (z·sinθ + y_cam·cosθ)    height above the floor
```
`θ` = camera pitch below horizontal, `H_cam` = camera height above the floor. Defaults 0° and 1.3 m until the camera is levelled (§8). The direction grids `(u−cx)/f` and `(v−cy)/f` are precomputed once.

**Noise model for height:** `σ_h(r) = 0.015·r + 0.01` m (`NOISE_K = 0.015`, from `k = H_cam·σ_d/(f·B)` with σ_d ≈ 0.3 px, rounded up). A pixel is a possible obstacle if its height exceeds `0.15 m + 2.5·σ_h(F)` and is below `H_MAX = 2.0 m` (head height); only pixels within 70° of the optical axis (`|X| < 2.7·F`) and `0.3 < F < 5 m` are considered.

## 8. Stage 5 — Camera levelling

The geometry above is only correct if the camera tilt and height are known; without them a floor or ceiling looks like a wall of obstacles.

* **Floor fit (`fit_ground`, `nav/floor.py`):** RANSAC plane through the 3-D points of the lower image rows (55–100 % of the height, `0.3 < z < 4 m`), 300 iterations, inlier distance 4 cm, ≥ 25 % inliers required, then SVD refinement on the inliers. Camera frame plane `n·P = d` gives **height = d**, **pitch = atan2(n_z, n_y)**, **roll = atan2(n_x, n_y)**.
* **Manual levelling:** `/level` (dashboard button). Accepted only if inlier fraction ≥ 0.35, |roll| < 8°, 0.6 < height < 2.2 m, −5° < pitch < 45°; the result is spoken ("Levelled. Camera tilt N degrees, height H meters") and saved to `nav/mount.json` (per-wearer file, not in git).
* **Auto-levelling at every start:** every 6th frame while un-levelled, the same fit must pass (pitch 3–45°) **six times in a row** with pitch std < 1.5° and height std < 0.06 m; the medians are then adopted in memory only. It needs ~7 s of floor in view.
* **Floor alerts stay OFF until a mount exists** (`S.mount`), and the un-levelled guard (§11) limits what can sound.
* Guidance for the wearer: tilt the cameras down 15–20° so the floor is visible from ~1.4 m (see `docs/MOUNTING.md`); lean changes tilt while walking and can cause false alarms.

## 9. Stage 6 — Obstacle extraction

`obstacle_ok`, `sectors`, `analyse_cues`, `analyse_zones`, `_solid` in `nav/hazards.py`.

### 9.1 Candidate pixels
`obstacle_ok(F, X, height)` marks pixels that are *above the floor and below head height* (§7), then removes stereo speckle:
1. 5×5 morphological **opening** (kills thin streaks and isolated specks — typical SGBM mismatches on blank or dark surfaces);
2. connected components; a component is kept only if its area ≥ `MIN_BLOB_PX = 600`, both sides ≥ `MIN_BLOB_SIDE = 22 px`, and it is *solid* (area ≥ 35 % of its bounding box).
The result is cached per frame (the depth array identity is the key) because several callers need it.

### 9.2 Regions (what counts)
`WEDGE` (live-adjustable from the dashboard sliders or `GET /wedge`):
* **Corridor (default):** a straight lane the width of the walker: `|X| ≤ 0.6 m`, forward range `F ≤ 1.0 m`. **Flanks:** just outside the lane (`0.6 < |X| ≤ 1.5 m`, `F ≤ 3 m`) — *silent context only*, used to decide which side is free.
* **Wedge (alternative):** angular fan ±20°, radial range, flanks +25°.
Anything outside the counted region is "not an obstacle" for sound purposes (it is still drawn in blue-grey on the overlay).

### 9.2b False-positive rules learned from the recordings (current)
* **Solid mass doubled to 5000 px** (was 2500). Measured on the 8 labelled walks: SOLID_PX 2500 → 13 false-alarm frames at 5000 (27 → 13 at the half-resolution stereo setting), 0 missed obstacle frames; 6500 and above start missing a small real obstacle (6 frames), so 5000 is the largest value with zero misses. Cue-level statistics: real obstacle masses have a median closed mass of 36 000 px, phantoms 6 000 px.
* **Next-nearest cluster (`CLUSTER_TRIES` = 3):** if the nearest cluster is a small phantom (window glare, far wall) the next-nearest *solid* one is tried, so a real object behind a phantom is no longer hidden.
* **Side objects (`SIDE_RANGE_M` = 1.0):** objects beside the lane (flank zones) now sound too, only within 1.0 m (+0.25 hysteresis), each in its own earbud; severity for them ramps over near → 1.3 m. Effect on the 22 left/right recordings: sound frames 35 → 25 % (left walks) and 38 → 24 % (right walks); the share of side-correct sounds rose from about 60 % to 75 % (left walks: left 465 / right 154; right walks: right 576 / left 195). No unlabelled ground truth exists for these walks, so this is a proxy; a visual check of sampled cue masks showed mostly real objects (chairs, desk edges, pillars) with a few doubtful frames left (blur, window edges).
* Tools: `tools/cuestats.py` (per-cue appearance statistics), `tools/cluster_view.py` (shows which pixels make the cue), `tools/soundcount.py` (sound frames and side split on any walks), `tools/evalold.sh` (the 8 labelled walks).

### 9.2c Blur gate (`nav/quality.py`)
A motion-blurred frame gives stereo garbage (phantom 'obstacles' on smooth smears), so it must not produce hazard cues. Sharpness = variance of the Laplacian of the left lores image; a frame is *blurred* when it is both absolutely soft (< 15) and clearly softer than the median of the previous 8 frames (< 0.85×) — the second test keeps a steady blank wall from silencing the vest. Blurred frames contribute no cues (the arbiter's 0.6 s hold bridges 1–3 frame gaps). Measured over the 32 recordings (11 k frames): median sharpness 35, 10 % of frames < 14.6; hand-picked blur frames 8.6–11.7, real-object frames 16–45. Effect: sound frames 24.5 % → 22.0 % on the left/right walks (187 frames); the 8 hand-labelled walks are unchanged (0 missed obstacle frames). `BLUR_GATE=0` disables it; `BLUR_ABS` / `BLUR_REL` tune it. Weakness: a threshold on one global number — a genuinely blank, close wall right after a sharp scene could be gated; `tools/blurstats.py` gives the per-frame numbers.

### 9.3 Cue per sector (`analyse_cues`)
For each of `left` (flank), `ahead` (lane), `right` (flank):
1. need ≥ `MIN_POINTS = 90` candidate pixels;
2. **nearest cluster:** pixels within 0.4 m of the 3rd-percentile range; need ≥ max(25, 30) of them;
3. distance `d` = median range of that cluster;
4. **solid-mass test (`_solid`)** — added after analysing the first recorded walks: the cluster, closed with a 5×5 kernel, must contain **one connected mass** of at least `max(600, min(2500, 2500·(1.15/d)²))` pixels. Pixel area falls with `1/d²`, so the limit does too. Rationale: real obstacles inside 1 m are large masses (10th percentile ≈ 5300 px, median ≈ 19 500 px); phantoms (edge strips, texture mismatches) in clear frames were mostly < 1900 px. Thin strips such as the top edge of a whiteboard 2 m away (which read 0.72 m) are rejected;
5. azimuth `atan2(median X, median F)`;
6. **overhead classification:** 5th-percentile height > 0.5 m, < 30 % of pixels below 0.6 m, and `d ≥ 1.8 m` → kind `overhead` (head-height object); inside 1.8 m everything is a plain `obstacle`;
7. **severity** `sev = clip((far − d)/(far − near), 0, 1)` with `near = min(0.8, 0.6·range)` (0.6 m for the 1.0 m range) and `far = range` for the lane (flanks: 1.0–3.0 m).

`analyse_zones` additionally reports the 5th-percentile distance of any candidate in each zone (lane up to 5 m) for the dashboard bars.

## 10. Stage 7 — Floor hazards (steps, stairs, drops)

`analyse_floor` (nav/floor.py), only when levelled. Along the walking corridor (`|X| < 0.45 m`, `0.7 < F < 3.2 m`, `−1.2 < height < 1.0`):
* build a **height profile** in 0.25 m forward bins (median height per bin, ≥ 15 points);
* skipping the first two bins (floor reference from levelling, `base = 0`): the first bin with `height > max(0.10, 2·σ_h)` is a **step up**; the first with `height < −max(0.12, 2.2·σ_h)` is a **drop** (kerb, stair down);
* **stairs** = at least two height changes > 0.08 m between neighbouring bins and a total spread > 0.25 m.
`floor_cues` turns a drop into a cue with severity ramped over `range + 0.3 m` (a drop is warned slightly earlier than an obstacle) and a step into an obstacle cue (note "step").

## 11. Stage 8 — Un-levelled guard

While no mount is known (`unlevelled_filter`): obstacle *candidates* inside 1.2 m are kept; a view dominated by one surface is held back **only if it is plane-like**.
* `big` = fraction of the image covered by counted + ignored obstacle regions. If `big > 25 %` the region is tested with `plane_like`: fit inverse depth versus image row; a floor/ceiling seen at the wrong tilt has `r² > 0.7` and a relative change over the rows > 0.4, whereas a person or wall standing in front of the camera has nearly constant depth down the rows (`r² ≈ 0.03–0.12`).
* Only when both are met the cues are suppressed and the event "view dominated by a floor/ceiling-like plane" is logged.
This replaced a blunt "more than 25 % of the image → suppress" rule that silenced two real people at 0.55 m. Validated on synthetic planes and on real person/wall frames; **not yet validated on a real recorded ceiling**.

## 12. Stage 9 — Object detection on the NPU

`nav/detector.py`: **YOLOv8s** (COCO-80, Hailo-8 HEF `/usr/share/hailo-models/yolov8s_h8.hef`) with **on-chip NMS**, ≈12 ms. Input: the rectified left image resized to 640×640 RGB; output per class `[y1, x1, y2, x2, score]` normalised boxes, threshold 0.4, scaled back to image pixels. The object's distance is the **median depth over the central half of its box** (needs ≥ 25 valid pixels), bearing from the box centre.
**Detections do not drive hazard decisions.** They are drawn on the overlay and listed in the status. (A legacy `AlertPolicy` class in `hazards.py` that used them for spoken object announcements is no longer on the live path.) Reason: the geometric obstacle path works for *any* shape, including unknown objects, which a COCO detector cannot see.

## 13. Stage 10 — Decision: gate, steer, arbiter

Code: `nav/arbiter.py`. Input: the cue list of the frame. Output: audio cues, speech lines, a dashboard summary.

### 13.1 Gate
Only cues with `zone == "ahead"` can make a sound; flank cues never do. A cue passes while `dist < range (+0.3 for drops) (+0.25 hysteresis while already on)`.

### 13.2 Steer (guidance state; no sound or words by default)
Active when a gated ahead-hazard is closer than `range` (1.0 m) and stays active until `range + 0.3 m` (hysteresis). It computes which side is free:
* `clear[side]` = nearest flank cue distance on that side (9 m if none); `need = max(1.5, min(hazard distance + 0.5, 2.5))`; a side is OK if `clear ≥ need`;
* neither side OK → **STOP** cue (warble) with the note "both sides blocked";
* one side OK → steer there; both OK → the clearer side by > 0.3 m, otherwise away from the hazard's azimuth;
* the current direction is kept unless the other side is clearer by > 0.5 m (prevents left/right flip-flopping).
The steer cue is placed at azimuth ±40° so the beep is panned toward the way to go.

### 13.3 Arbiter (stability, ranking, speech)
* **Identity:** `kind + round(azimuth/20°)` — one tracked cue per object direction.
* **Smoothing:** severity `0.5·old + 0.5·new`; distance averaged the same way.
* **Confirmation:** a cue must be seen in **≥ 2 frames if closer than 1 m, ≥ 3 frames otherwise** (hits decay by one per missed frame) and have `sev > 0.02`.
* **Hysteresis:** a vanished cue is held for **0.6 s** before it ends.
* **Ranking:** `WEIGHT[kind]·(0.3 + sev)` with weights system 1.2, stop 1.1, steer 1.0, drop 1.0, moving 0.95, overhead 0.9, obstacle 0.7; at most `MAX_CUES = 4` tracked; **only one continuing sound at a time — the most urgent obstacle** (steer/stop are separate guidance cues).
* **Alarm state with hysteresis:** `sev ≥ 0.75` enters ALARM (beeps 30 % faster), leaves below 0.65.
* **Hazard speech is OFF by default (`SPEECH_LEVEL=0`, dashboard "Speech" button):** the hazard output is beeps only and silent when the path is clear; spoken words are reserved for system messages (start-up, vision lost, depth unreliable, heat / low power). The phrases below exist only at level 1:
* **Speech level 1:** "Move slightly left/right" when a steer starts; "Approaching obstacle in N metres, move X" when it has closed by ≥ 0.7 m (≥ 1.2 s apart); "Stop. Obstacle in N metres" (≥ 3 s apart); "Walk straight" 0.8 s after the guidance has ended for good (after ≥ 1 s of steering). Level 0 = sounds only; words are then reserved for system messages.

## 14. Stage 11 — Sound and speech

`nav/sound.py`, `nav/audio_daemon.py`, `nav/speech.py`.

* **Separate process** reading JSON lines from stdin (`cues`, `system`, `say`, `volume`, `test`). The main process sends the *current* cue set every frame; the daemon expires them after **0.8 s (`TTL`)** — if the main process stalls, hazard sounds stop rather than repeating a stale warning, and the watchdog speaks.
* **Rendering:** 48 kHz stereo in 20 ms chunks, soft clipper (`tanh`), written to `pw-cat` (PipeWire) with `--latency 40ms` and a tiny pipe so writes pace real time.
* **Position — three clear positions (current)**: bearing left of the centre band (`SOUND_CENTRE_DEG` = ±8°, with ±2.5° hysteresis so a boundary bearing does not flip sides; measured on three left-obstacle walks: the old ±18.6° band sent 72 % of the sounds to both ears, ±8° gives left 46 % / both 29 % / right 25 %) → **left earbud only** (right channel is silent), right of it → **right earbud only**, inside it → **both**. A continuous ITD/ILD pan (≤12 dB) was tried first and was hard to tell left from right, so it was replaced. **Distance code for obstacle beeps:** pitch 500 Hz at 1.0 m rising logarithmically to 1500 Hz at 0.4 m (range fitted to the left-obstacle recordings: 5-95 % of obstacle distances = 0.49-0.92 m), loudness ∝ 1/distance (0.30 at 1 m, 0.60 at 0.5 m, cap 0.9), repetition faster when closer. Elevation (below) now changes *timbre only* (bright air layer above, dull layer below) because pitch is reserved for distance.
* **Sound table (`params`)** — frequency / duration / waveform / repeat period (seconds); period shortens with urgency `u`; alarms are 30 % faster:
  | kind | design |
  |---|---|
  | obstacle | 600+500u Hz, 0.10 s beep, period 0.9−0.6u |
  | steer | 650+250u Hz, 0.09 s beep, period 1.0−0.55u, panned to the free side |
  | stop | 450 Hz, 0.20 s warble (28 Hz modulation), period 0.6 |
  | drop | 420 Hz, 0.24 s downward chirp, period 0.9−0.65u |
  | overhead | 1000+400u Hz, 0.18 s upward chirp |
  | moving | 750+250u Hz, 0.22 s warble |
  | system | 300 Hz, 0.14 s harmonic tone, played as a **triple pulse**, repeats every 1.2 s while the fault lasts |
  8 ms fade in/out removes clicks; distant cues are quieter (`gain = 0.40/(1+0.12·max(0, dist−1))`).
* **Elevation (3-D position):** every cue also carries a vertical bearing `el` = atan2(median object height − camera height, distance) in degrees (+ above, − below the camera; floor steps and drops are fixed at −40°). The arbiter smooths it (0.6/0.4) and the engine renders it in 10° steps. Within ±12° the beep is plain (**straight ahead = both earbuds, level**). Beyond that, three cues grow with |el| (full strength at 45°): **pitch** ±2 semitones, a **glide** (beeps rise 14 % across the beep for above, fall for below), and a **timbre** change: above adds an octave partial plus a bright 7.5 kHz noise layer, below adds a dull 300–2500 Hz layer. Elevation and azimuth combine (a left-above object is panned left and bright/rising). Honest limits: this is a synthetic stand-in for pinna/HRTF filtering, not a measured HRTF; earbud vertical localisation is weak and varies per person, so treat pitch/brightness as a learnable code. Not validated by ear. `GET /test?kind=obstacle&az=0&el=40` plays any position.
* **Speech:** `espeak-ng -s 175 -v en-us`, resampled to 48 kHz and mixed at 0.9. **Beeps duck to 35 % while speaking.** Priorities 0 (system/urgent) … 3; a higher-priority phrase interrupts, a lower one waits (kept ≤ 2 s). Mute (`/mute`) keeps logging decisions.
* **Why Bluetooth latency matters:** the 40 ms stream latency is only the Pi side; the earbuds add 100–250 ms.

## 15. Stage 12 — Watchdogs and fail-safes

`watchdog()` (app.py), 5 Hz, **reads only `/sys`**:
| Condition | Action |
|---|---|
| no completed pipeline frame for > 0.8 s, or ≥ 2 consecutive bad (covered/black) frames | vision = lost; system pulse on; "Vision lost. Use caution" (repeat every 8 s); "Vision restored" after 0.5 s of recovery |
| valid-depth fraction < 4 % for > 2 s | "Depth unreliable. Use caution" + pulse; "Depth restored" |
| SoC temperature ≥ 80 °C or undervoltage flag (hwmon `rpi_volt`), checked every 5 s | "Warning. System hot or low power…" / "Warning. Low power supply" (≤ once per 60 s) |
| fps < 4 (sustained) | slow-performance warning (≤ once per 60 s) |
| detector exception | "Object recognition stopped" (system event); the geometric path continues |
| audio helper process dead | whole service exits (code 3) → systemd restarts it cleanly |
| pipeline crash | traceback logged, exit 1 → systemd restarts in 3 s; "Navigation ready" is spoken on restart |
Hazard sounds are **suppressed while the lens is covered** (junk depth) and the system pulse plays instead.

## 16. Web interfaces

Served by the main process on port 8080.
* **`/` dashboard:** live panels (decision overlay with red = counted obstacle, blue-grey = looks solid but ignored; depth map; rectified left/right; raw stereo and neural panels when fusion is on), zone bars, status/timing, the event log (cues, speech, system messages), region sliders, buttons: Mute, Speech level, **Depth: raw stereo / FUSION**, Level camera. Panels refresh by polling single JPEG snapshots (`/snap/<name>`, ~3 fps) — **not** MJPEG streams, because browsers allow only six connections per host and six held streams froze the buttons.
* **`/record`:** live camera + overlay, Start / Pause / Stop with a scenario tag (clear_indoor, obstacle_ahead, pass_beside, mixed), saved-walk list with Play (scrubbing, 0.5–4× speed, per-frame sounds/zones) and Delete (requires confirmation; refuses a walk being recorded).
* **`/calibrate`:** see §4.
* **`/review`:** every recorded walk re-run through the *current* code and sorted into **TP** (sound with a real obstacle within ±3 frames), **FP** (sound, no obstacle) and **FN** (obstacle, no sound); thumbnails show the left image with the pixels that made the sound in red and the reference obstacle outlined in green. Filters: class, scenario, walk, marked/unmarked; click a frame for the large overlay plus the raw left/right camera images, and mark it **Real obstacle here / No obstacle here** — marks are stored in `captures/review/marks.json` and immediately re-sort the frame (sound + real → TP, sound + none → FP, no sound + real → FN). Built by `python3 -I tools/build_review.py [walk ...]` (about 1 min per walk; rebuild after changing detection code); served from `nav/review.py` (`/review`, `/review/index`, `/review/img`, `/review/mark`). **Reference (v2, with grouping):** pieces of one object closer than 25 px are grouped before the size test (stereo fragments real objects); a group needs ≥ 3000 px, fill ≥ 0.15 and a real-world size (≥ 0.18 × 0.15 m, border side exempt); persistence (≥ 4 of 7 frames) tolerates camera motion (5 small-px dilation); blurred frames are excluded. Tuned on 22 frames judged by eye with `tools/ref_probe.py` (16/22 agree; the remaining disagreements are far-corridor phantoms, trees, and two near objects) — small set, easy to over-fit, treat as a proxy. Offline runs: `~/openvest_offline` on the 20-core box (`run_review.sh`, 16 parallel processes). Older text: walks `20261212_*` use their hand-checked `annotations.json`; all other walks use an automatic non-causal reference (5-frame median depth, level-corrected geometry, solid mass ≥ 1200 px within 1.0 m and ±1.0 m sideways) which is a *proxy* — it shares the stereo sensor with the system and can be wrong in either direction, which is exactly what the marks are for. Thumbnails: every FP and FN (capped 160 per walk, evenly spread) and up to 40 TP per walk; the counts in the table are exact for all frames. Walks with an `analysis_window.json` are cut to that window.
* **JSON/commands:** `/status`, `/depthmode?m=`, `/mute?on=`, `/verbosity?v=`, `/wedge?…`, `/test?kind=…` (play a test sound), `/level`, `/rec/*`, `/calib/*`.

## 17. Recording, labelling and evaluation

* **Recorder (`nav/recorder.py`):** the pipeline does a non-blocking `queue.put` of the raw frame pair plus the decision record; a niced writer thread JPEG-encodes (q95, ≈45 KB/frame, ≈1.6 GB/hour) and appends `decisions.jsonl` (raw cues, audio, speech, zones, floor, fps, wedge, levelled flag, headline). Dropped frames are counted; recording stops if free disk < 2 GB. Measured overhead: none (depth 101 ms, latency 178 ms with and without).
* **Labelling without annotating frames:** the person only tags the scenario. `tools/autolabel.py` infers per-frame reference labels *non-causally* (it may use future frames): 5-frame median depth, keep 0.45 m < depth < range inside the corridor, 9×9 opening, a solid mass ≥ 1200 px and ≥ 40×40 px must remain, runs < 4 frames dropped, gaps ≤ 3 bridged → `annotations.json` (clear_walk / obstacle_ahead segments + reference distance). `tools/annotate.py` makes 3×3 review sheets (tiles ≈1 s apart with depth tint, live decision, distance ahead, yaw shift) so a human can eyeball the labels.
* **Replay (`tools/replay.py --rerun`):** re-runs the *saved frames* through the **current** code (depth, hazards, arbiter) so a change can be scored on old data. Score at frame level: *false-alarm frame* = a sound with no reference obstacle within ±3 frames; *missed frame* = a reference-obstacle frame with no sound within ±3 frames. Depth is cached per walk (`depth_cache*.npz`, keyed by a hash of `depth.py`, atomic writes). `tools/evalall.sh` runs every walk in one niced process. **Acceptance rule: missed obstacle frames must stay 0.**
* **Caveats:** the labels come from the same depth sensor (partly circular); all thresholds were tuned on the same 8 walks (one dim office, night, handheld low, camera never levelled); they are regression tests, not ground truth.
* **Other tools:** `relcache.py` (neural depth cache), `stillbench.py` (temporal-noise benchmark on a still clip; subtracts `cv2.phaseCorrelate`'s constant 0.5 px bias), `jitter.py`, `pmic_sample.py` (power profile).

### Results on the 8 recorded walks
Before → after the disparity-limit invalidation and solid-mass test (false-alarm frames / clear frames; missed obstacle frames stayed 0 of 86):

| walk | before | after |
|---|---|---|
| clear (214 frames) | 47 % | 4 % |
| obstacle ahead ×4 | 5 / 27 / 22 / 84 % | 0 / 0 / 0 / 10 % |
| pass beside ×3 | 47 / 37 / 56 % | 5 / 1 / 2 % |

The 4 remaining clear-walk events: two real near objects (0.8 m table, 0.9 m chair) the conservative labeller missed, one blurred single frame, one trailing "Walk straight".

### Experiments and decisions
| experiment | outcome | decision |
|---|---|---|
| Hailo zoo StereoNet (stereo depth network) | 196 ms in-process, 5 fps benchmark (zoo claims 10.8), near chair (0.5 m) read as far, 6 contexts compete with YOLO | rejected |
| SCDepthV3 / FastDepth / Depth Anything V2 small | relative depth only (3–34 ms) | only as optional fusion input |
| YOLOv11s / YOLOv11m / YOLOv8m | no accuracy gain on these frames, 2–3× slower; YOLO26 has no on-chip NMS | keep YOLOv8s |
| Cityscapes segmentation (SegFormer-B0 135 ms, DDRNet 53 ms) | office labelled building/car/train/road; chairs missed | unusable indoors; no ADE20K/NYU model for Hailo-8 |
| stereo + neural fusion | see §6 | optional, off |
| block size 7 / Gaussian pre-blur | false-alarm frames 14 → 22 / 20 | rejected |
| left/right brightness equalisation | false alarms 14 → 6 but **missed obstacles** on 2 walks | rejected (env switch `STEREO_PHOTO`, default none) |
| arbiter distance-jump reset | no measurable effect | reverted |

### Still-camera jitter findings
Clean still clip, chair ≈ 1 m: disparity std 0.23 px raw / 0.16 px filtered / 0.20 px neural-alone / 0.16 px fusion; nearest distance ahead 0.99 m ± 1.1 cm; no cue switching. The remaining visible flicker is holes switching on/off (~2 % of pixels per frame) and occasional jumps; it does not affect decisions. A walking-time (motion-compensated) filter was considered and judged unnecessary given the measured decision stability.

## 18. Timing budget and optimisation survey

### Optimisation survey (what was measured and what was done)
Per-stage profile of the real pipeline on recorded frames: `python3 -I tools/profile_pipeline.py captures/walks/<walk> 40` (stop the service first for clean numbers; `STEREO_SCALE` selects the path).

| stage | full-res (old), ms | now (scale 0.5), ms | notes |
|---|---|---|---|
| rectify (2 colour remaps) | 4.8 | 4.8 | could be done on grey only |
| SGBM | 75 | 11 | the dominant cost; cost ∝ pixels × disparities |
| temporal filter | 12 | 2 | now on the small grid |
| upsample | – | 2 | |
| projection | 3.5 | 3.5 | |
| obstacle_ok | 6.3 | 5.9 | |
| zones / floor / cues | 4.6 / 3.9 / 8.3 | same | |
| **sequential total** | **120** (8 fps) | **47** (21 fps) | |
Found and fixed in the live loop: the covered-lens check computed mean+std of both full colour frames (36 ms) — now on a 4× subsample (4.6 ms). Dashboard `valid fraction` subsampled.
Tried and rejected: running stereo (stage A) and decisions (stage B) on separate threads — measured *slower* (11.5 fps, latency 190 ms) because both stages are numpy/OpenCV code contending for the Python GIL and 4 cores; reverted.
**Live result: 5 fps / 190 ms → 12–14 fps / 70–130 ms** (lower while the dashboard is open: its drawing thread takes CPU). The Hailo-8 is not the bottleneck (YOLO 12 ms; ~60 ms with the depth network). The limits are now the **Pi 5 CPU** (4 cores, 2 GB, already at max clock; the SoC also throttles on the weak power supply) and the **camera frame rate** (requested 20 fps). Remaining candidates, not done: run projection/obstacle extraction on the half-resolution depth (≈4× cheaper, needs the pixel-area thresholds re-tuned and re-evaluated), grey-only rectification, moving the stereo matching to a native thread-free implementation, and a faster SoC (Pi 5 is the only supported board for this HAT).

### Timing budget (before the speed work)

Raw-stereo mode on the Pi 5 (2 GB), 656×492:
| stage | ms |
|---|---|
| capture wait | frame-paced |
| rectify + SGBM + temporal filter | ≈100 |
| projection + zones | ≈30 |
| floor | few |
| cues + arbiter ("policy") | ≈14 |
| YOLOv8s (NPU, other thread) | ≈12–16 |
| **end-to-end** | **≈170–190 ms at ≈5.3–5.5 fps** (target < 150 ms; + Bluetooth) |
Fusion mode: depth ≈150 ms, ≈4.1 fps, latency ≈240 ms. At 5 fps and 0.4–1.4 m/s walking speed, the 1 m warning range gives about one to two seconds of notice; the latency eats a meaningful part of it.

## 19. Parameter reference

| group | parameter | value | where |
|---|---|---|---|
| stereo | size / max_disp / block | 656×492 / 80 / 5 | depth.py |
| stereo | min measurable depth | 0.406 m | `f·B/79` |
| stereo | pinned-disparity invalid | `≥ max_disp − 3` | depth.py |
| temporal | alpha / hold / tol | 0.4 / 2 / 0.75 px or 5 % | `TemporalFilter` |
| obstacle | base height / σ-factor / H_MAX | 0.15 m / 2.5 / 2.0 m | hazards.py |
| obstacle | blob min area / side / fill | 600 px / 22 px / 0.35 | hazards.py |
| obstacle | solid mass | 5000 px (∝ 1/d² beyond 1.15 m, floor 600), env `SOLID_PX` | `_solid` |
| region | corridor half-width / range / flank | 0.6 m / 1.0 m / +0.9 m to 3 m | `WEDGE` |
| severity | near / far | 0.6 m / 1.0 m | `near_m`, `ramp` |
| arbiter | confirm | 2 hits (<1 m) / 3 hits | arbiter.py |
| arbiter | hold / alarm on-off / max cues | 0.6 s / 0.75-0.65 / 4 | arbiter.py |
| steer | on / off / need | 1.0 m / 1.3 m / ≥1.5 m free | `Steer` |
| audio | TTL / duck / latency | 0.8 s / 35 % / 40 ms | audio_daemon.py |
| levelling | inlier / tilt / height | ≥0.35 / 3–45° / 0.6–2.2 m | app.py |
| watchdog | vision lost / valid-depth / temp | 0.8 s / <4 % for 2 s / ≥80 °C | app.py |
| fusion | RANSAC / bins / keep mass | 120 × 6000 px / 16 / 3000 px | depth.py |

## 20. Failure modes and known limits

* **Blind zone < 0.41 m:** an object closer than the stereo limit is not matched (its pixels are invalid). A short-range second pass at lower resolution would cover it; untested because the recorded walks never get closer than ≈0.56 m.
* **Textureless and glossy surfaces:** blank walls, glass, black or glossy floors produce no stereo depth; "dark = no depth" on the panels. The watchdog only warns when < 4 % of pixels are valid.
* **Dim light / motion blur:** the main source of phantoms and misses; single blurred frames can still raise a false alarm.
* **Independent auto-exposure** on the two cameras can make left/right brightness differ by 6–20 % at times, perturbing matches. Not shown to matter on the clean clip; equalising in software cost obstacle misses, so it is not used.
* **No IMU:** body pitch changes alter the tilt the geometry assumes; levelling is a one-off per mounting.
* **Range 1 m, one to two seconds of warning;** frame age ≈190 ms plus Bluetooth latency.
* **Detections are display-only;** unknown object classes are handled only by the geometric path.
* **Power:** the Pi reports "Low power supply" and the kernel logs undervoltage events under load; supply quality must be fixed before field use. Two power cuts happened during development.
* **Bluetooth earbuds do not auto-reconnect after a reboot.**
* **Not validated:** by ear on the real earbuds, in a real browser, on real ceilings, in daylight or other rooms, with a calibration of a different rig.

## 21. Design decisions log

1. **Depth-only hazard decisions** (detector display-only): geometry works for any obstacle shape and does not depend on a class list.
2. **Corridor, not wedge, by default:** a constant-width lane matches the walker's body, and avoids alarms on objects that are merely to the side.
3. **One sound at a time**, three earbud positions: minimises cognitive load. Position: continuous binaural panning of the object's bearing (an earlier version used three fixed positions). None of the sounds has been validated by ear on the earbuds yet.
4. **Confirmation instead of single-frame decisions**, but only 2 frames inside 1 m: robust against flicker without adding noticeable delay when it matters.
5. **Temporal filter accepts approaching changes immediately,** only large jumps need confirmation: delaying a real approach is more dangerous than flicker.
6. **Fail loudly:** every degradation (vision, depth, heat, power, speed, helper) is spoken and/or pulsed.
7. **Audio engine in its own process, started first,** because the NPU hangs if the main process forks after initialising it.
8. **Evaluation on saved frames with inferred labels:** the wearer only tags the scenario; improvements are scored by replaying recordings through the current code, and a change is accepted only if it adds no missed obstacle frame.
9. **Keep raw stereo as the default and fusion optional:** fusion looks better but gave no measurable safety benefit and costs ≈50 ms.
10. **Public models on Hailo-8:** evaluated and not adopted, see §17.

## 22. RAFT-Stereo on the Hailo-8 (experiment, not in the live service)

Code: `tools/hailo_raft/`. Models: `models/raft_v2/*.hef`. Nothing in `nav/` uses it.

**How it is split.** The Hailo compiler cannot take RAFT-Stereo-realtime in one piece, so it is three networks plus numpy: left encoder, right encoder, and one GRU update step (all on the chip; compiled with the Hailo Dataflow Compiler 3.34.0 from a `uv` environment, no Docker), and on the CPU: the correlation volume, its lookup, and the convex upsampling. Input is the rectified image rows the vest keeps (433 rows), padded to 448x672. The step runs 7 times per frame.

**Why the first version was wrong and how it was fixed.** With plain 8-bit quantisation the hidden state of the GRU is rounded again at every iteration and the error compounds (about 5 px different from PC float RAFT). Fixes, each tested in the Hailo emulator (it reproduces the chip: 0.49 vs 0.56 px drift): clip the flow to the range the vest uses (-11..1.5 at 1/8 scale) before calibrating; recalibrate with real frames at iterations 0/2/4/6; 16-bit on the GRU state-update layers (`alls_gruA.txt`). Putting 16-bit on the flow head did not help.

**Difference from PC float RAFT on the chip** (8 frames of one walk; median |chip - float| in disparity px): 0.5-1.1 px on ordinary frames. On the far-tree frames (#307, #371) it is still 1-3 px median with a long tail (90th percentile 4-22 px). That is "differs from RAFT on the PC", not accuracy: there is no real ground truth for these frames.

**Speed on the Pi 5** (nav stopped; 7 iterations): one frame at a time 2.8-2.9 FPS; with the three stages in threads (encode / iterate / upsample) 3.6-3.7 FPS; fewer iterations is faster (5 -> 4.5, 4 -> 5.1, 3 -> 5.6 FPS) but the far frames get much worse (median difference at frame 307: 1 px at 7, 5 px at 5, 9 px at 4). Sharing the chip with YOLOv8s at 10/s: YOLOv8s keeps its rate (37 ms each), RAFT drops to about 2.85 FPS. More worker threads did not help: the CPU side (numpy) is the limit.

**Not done / not working.** A step network without the mask head (to skip the 576-channel mask on 6 of 7 iterations) failed to compile ("33 L4 memory cuts max 28"). It is below the vest's 10-12 FPS and the far-tree frames are not right, so it is not a replacement for the stereo matcher in the live path. Next steps if wanted: move lookup/upsampling out of numpy (compiled code), try the Hailo Model Zoo StereoNet as a faster baseline.

## 23. Fast-FoundationStereo on the Hailo-8 (port started, stopped after the chip-speed measurement)

Tools: `tools/hailo_ffs/` (`export_feat.py`, `probe_ops.py`, `parse_probe.py`, `bench_cpu_parts.py`), `tools/newmodels/ffs_profile.py`. Licence: NVIDIA research/non-commercial. Checkpoint 20-30-48.

**Where the time goes on the 20-core PC** (6 threads, 448x672, 8 refinement steps; ms): 3D cost-volume regularisation ("hourglass") 447 (192 disparities) / 219 (96), picture features (both images) 190, refinement steps (GRU) 200, volume attention 190 / 96, classifier 66 / 36. Total 1.37 s / 0.91 s. **Using 96 disparities instead of 192 changes the result by 0.11 px (median) and still covers the vest's 0.42 m near limit** (60 mm baseline, 537 px: 96 px = 0.34 m).

**What the Hailo compiler (DFC 3.34, Hailo-8) does with the network's parts**
- 3D convolutions: the parser says "OK" but reads the 5-D volume wrongly (folds depth into channels, kernel shape does not match). Run in the emulator against the original ONNX the output differs (max abs diff 2.5 on values of size 0.3). So they must be rewritten as 2-D convolutions by hand (depth folded into channels, weights built exactly from the 3-D weights; each 3-D layer becomes one dense 2-D layer with 500-700 channels, the 17-tap depth convolutions become banded 1x1 convolutions). Not yet done.
- Picture feature network (EdgeNeXt-small + deconvs): fails to parse at the transposed ("cross-covariance") attention blocks (`xca/proj`, shape mismatch). Needs either a rewrite of those 3 blocks or cutting the network there.
- Disparity attention (4 small transformer layers over 24 disparity steps) and the trilinear up-sampling: would stay on the CPU (small tensors).
- The refinement step looks up 2 levels x 9 neighbours of a **28-channel** volume (RAFT: 36 numbers per pixel, here 522) and a gather cannot run on the chip, so it stays on the CPU.

**What the Pi's CPU parts alone would cost** (numpy, nav stopped, real shapes, random numbers): correlation of left/right features only over the 24 shifts that matter 177 ms; one lookup of one level 66 ms (second level about half) so about 100 ms per refinement step, **about 0.8 s for 8 steps**. CPU parts alone are therefore about 1 s per frame, before any chip time. RAFT-Hailo is 0.36 s per frame in total.

**Estimate: even if every compile works, Fast-FoundationStereo on the Hailo would run at about 1 FPS or less on this Pi, about three times slower than RAFT on the Hailo.** Fewer refinement steps (4) would bring it to maybe 1.5 FPS. The port also needs a hand-made 3-D to 2-D rewrite with int8 accuracy risk on the cost volume, which RAFT did not need.

**Cheaper settings, measured on the PC** (`tools/newmodels/ffs_variants.py`, 6 frames incl. the far-tree frames; reference = 192 disparities, 8 steps, full size, 1.44 s; "diff" = how far from that reference, not accuracy):
| setting | PC time | median diff | 90% diff |
|---|---|---|---|
| 96 disparities, 8 steps | 0.96 s | 0.75 px | 8.8 px |
| 96 disparities, 4 steps | 0.80 s | 1.27 px | 9.7 px |
| 96 disparities, 2 steps | 0.71 s | 1.72 px | 12.5 px |
| half-size picture, 64 disparities, 8 steps | 0.33 s | 2.9 px | 25 px |
The large 90% value is mostly frame #437, where the reference has disparities above 96 px. Looking at the pictures: 96 disparities + 4 steps is almost the same as the reference; **half-size pictures give clearly wrong depth on frames #367 and #371, so they are ruled out**.

**CPU parts in C instead of numpy** (`tools/hailo_ffs/bench_c_parts.py`, gcc -O3 + OpenMP, 4 threads, measured while `nav` was running so slightly pessimistic): correlation 45 ms (numpy 177), one lookup level 26 ms / 23 ms (numpy 66 / ~33). With 4 steps the CPU parts are about 45 + 4 x 50 = 250 ms per frame (numpy about 0.6 s).

**Updated estimate:** 96 disparities + 4 steps + C CPU parts = about 250 ms CPU per frame plus the chip time (unknown until the 3-D rewrite compiles). Best case about 2 FPS (more if stages overlap in threads as RAFT does), roughly level with RAFT on the Hailo, not clearly better. Not done: ONNX rewrite of the 3-D layers, the 3 attention blocks, compile, quantise, Pi runner.


**Port attempt (what was built and measured).**
- *Picture feature network:* the three attention blocks were rewritten (`tools/hailo_ffs/xca_rewrite.py`: channel-first layer norm from plain ops, fixed sizes, one 3-D matmul + softmax per head). Rewritten network equals the original in float (max difference 1e-5 to 3e-5, values 0.3 to 1.7), the whole network parses (766 layers), and the Hailo float emulator equals the ONNX output (max difference 1.5e-5 to 3.1e-5). Int8 quantisation of it was started and then stopped (calibration was very slow, never finished), so there is no int8 result.
- *3-D layers as 2-D layers* (`tools/hailo_ffs/fold3d.py`): depth is folded into channels; (3,3,3), (1,3,3) and banded (17,1,1) stride-1 convolutions reproduce the 3-D layer exactly (difference about 1e-6). Strided and transposed 3-D layers were not written.
- *Chip speed of the folded layers* (real HEFs run on the Hailo-8 with `hailortcli benchmark`, random weights, size = the 1/4-resolution cost volume, 24 disparities x 112 x 168): one (1,3,3) layer, 28 channels: **18 ms**; one (3,3,3) layer, 32 channels: **257 ms** (it spills to DDR). The network has at least three (3,3,3) layers at this size (volume filter, output block, classifier) plus the strided/transposed ones and the 4 refinement steps, so the cost-volume part alone would be well above RAFT-Hailo's whole frame (0.28-0.36 s).
- **Conclusion: Fast-FoundationStereo on Hailo + Pi CPU would be about 1 FPS or less, not faster than RAFT on the Hailo (2.9-3.7 FPS offline). The port was stopped here.** Untested possibility: formulating the (3,3,3) layer better than three slices + adds could bring it nearer 60 ms, but that still leaves a ceiling around 2 FPS.
- Cheaper way to use the same network: the PC run at 96 disparities + 4 steps (0.8 s on 6 threads of the 20-core machine) looks almost identical to the full setting on the tree frames, but is offline only.

## 24. Walk depth videos (RAFT-Stereo vs Fast-FoundationStereo) on /comparison/video_comparison.html

What it is: one video per outdoor walk, three panels side by side: rectified left camera | RAFT-Stereo | Fast-FoundationStereo, with a shared colour bar (turbo, red = near, blue = far, 0.4-10 m, log scale; grey = no distance).
Walks used: walk_ground, walk_3 (first 250 sampled frames of a 155 s recording only), walk-7, walk-8, walk-9, walk-10 (all 2026-12-14, courtyard / garden / covered walkway / trees). The indoor walks were not used.

How it is made (all on the 20-core PC, nothing on the Pi or Hailo):
1. `tools/newmodels/walk_depth.py <raft|ffs> <walk_dir> <out.npz> <stride> <max_frames> <threads>`: rectifies each pair exactly like the vest, runs the model and stores the disparity (float16).
   Every 2nd frame, at most 250 frames per walk. RAFT: the realtime split model, float, 7 iterations (about 0.6 s/frame alone). FFS: official 20-30-48 checkpoint, max disparity 96, 4 iterations (about 0.8 s/frame alone).
   Both are raw per frame: NO temporal filter. (The old cached RAFT maps `depth_cache_raft.npz` go through the vest's TemporalFilter, so they were not used; mixing a smoothed map with a raw one would be unfair.)
2. `tools/newmodels/walk_video.py`: draws the three panels (480x360 each), plays at the real walking speed (recorded frames / active seconds / 2), H.264.
3. `tools/publish_videos.py`: copies finished videos into `captures/comparison/`, writes `video_info.json` and calls `tools/make_video_page.py`, which builds `video_comparison.html` and adds a link on `/comparison`. Safe to re-run.
4. `tools/newmodels/walk_stats.py` prints plain counts (share of pixels with a distance, share nearer than 2 m, frame-to-frame change); not used on the page.

Server: `nav/app.py` serves `.mp4` under `/comparison/` with HTTP Range support (needed so the browser can seek); `nav/review.py` knows the mp4 type. nav must be restarted once for this.

Caveats (say these when showing it): no ground truth, so the videos show how the maps look and how steady they are, not which is more accurate. Both models run on the PC; on the Hailo only RAFT runs (about 3 fps), Fast-FoundationStereo does not (section 23). Timings in the logs are inflated because several jobs shared the 20 cores.

## 25. Blur test: hold the last sharp depth map (demo only, NOT in the live vest)

Idea (option 3 of the blur discussion): when the vest's blur check (`nav/quality.py` BlurGate) flags a frame, show the depth map of the last sharp frame for at most 3 frames (about 0.3 s at the recorded 9 fps), then show "no data". Not wired into `nav/`; this is an offline demonstration with both networks.
Tools: `tools/blur_runs.py` (runs the current BlurGate over walks, lists blur episodes), `tools/newmodels/walk_depth.py ... [start_file_number]` (consecutive frames), `tools/newmodels/blur_hold_video.py` (video + stats; `--hold=N`, `--stats-only`), page section built by `tools/make_video_page.py` from `captures/comparison/blur_info.json`.
Walks: `20261214_130927_walk_3` files 700-849 and `20261214_135952_walk-10` files 490-639 (150 consecutive frames each, every frame; RAFT 7 iterations float, FFS 96 disparities / 4 steps, both raw). Chosen because they have many short and some long blur episodes (38 and 43 of 150 frames flagged).
Results (plain counts, no ground truth): share of the picture nearer than 1 m on blurred frames as is vs with hold vs sharp frames: walk_3 RAFT 43 / 29 / 16 %, FFS 26 / 14 / 9 %; walk-10 RAFT 17 / 20 / 9 % (hold did NOT help here), FFS 14 / 6 / 7 %. Distance difference from the average of the sharp frames either side of a short episode: raw 2.1-2.5x, held 1.4-1.5x (this measure favours the hold by construction).
Limits: an old map is wrong when the camera turns or you walk on (a turn makes it visibly stale); episodes longer than 3 frames still have no data (6 frames of 150 on each walk); the vest's cue arbiter already holds cues 0.6 s, so the gain in the live vest would be limited to depth-based displays/checks. Needs a decision before any live change.

## 26. Exposure cap (blur fix, live vest, OFF by default)

**Why.** The stock camera tuning (`/usr/share/libcamera/ipa/rpi/pisp/imx219.json`, `rpi.agc`, mode `normal`) lets the shutter open for up to 30 ms at gain 2 and 50 ms at gain 4. A shutter that long smears the picture when the wearer walks, and a smeared picture is what the blur gate throws away. Indoors on the bench the camera was using 50 ms at gain 7 before any change.

**What it does.** `nav/app.py` `capped_tuning()` loads that tuning file, and writes two extra auto-exposure profiles into the `short` and `custom` slots: the shutter may go no longer than 16 ms (level 1) or 8 ms (level 2); once the shutter hits the cap, the camera raises gain instead (1 up to 10). Both cameras use the same level. The level is switched at run time with `AeExposureMode` (0 normal, 1 = 16 ms, 3 = 8 ms); no camera restart.

**Switch.** Button "Exposure cap" on the main page cycles off -> 16 ms -> 8 ms -> off and shows the shutter time and gain now. Endpoint `/expocap?level=0|1|2`. Start state with `EXPO_CAP=0|1|2` (default 0 = off); caps with `EXPO_CAPS_MS=16,8`. If the tuning file cannot be read the button says "unavailable" and the vest runs as before.

**What it costs.** Same light, shorter shutter, so the picture is darker and noisier (gain is at its 9.8 limit in a dim room). Measured on the bench (indoors, dim; 12 frames each): off 50 ms / gain 7 / brightness 99; 16 ms / gain 9.8 / brightness 62; 8 ms / gain 9.8 / brightness 39 (out of 255). In bright sun the cap should change little, because auto-exposure already picks short shutters there. Not yet measured outdoors, not yet measured whether stereo matching suffers from the extra noise or the lower brightness.

**Logging.** Every recorded frame in `decisions.jsonl` now has `exp_us` [left, right], `gain` [left, right] and `expo_cap_ms` (0 = off); `meta.json` has `expo_caps_ms` and `expo_cap_available`; `/status` has `expo_cap`, `expo_cap_ms`, `exp_ms`, `gain`. The two cameras update their exposure one frame apart, so left and right can differ for a frame when the switch is flipped.

**Comparing walks.** `python3 tools/expo_stats.py walk_dir ...` prints per walk the cap state, median/90th-percentile shutter time, median gain, the share of frames the blur gate calls blurred and the median sharpness number. These are counts about how the pictures look, not accuracy (no ground truth for new walks).

**Tested:** shutter/gain follow the switch on the live cameras (both through the test script and through `/expocap`); a 4 s test recording contains the new fields (deleted afterwards). Not tested: walking with it.


## 27. Sideways-shift fix and smoothing (live switches, OFF by default)

Code: `nav/depthfix.py` (`FixedStereoDepth`, a subclass of `StereoDepth`; `nav/depth.py` is untouched because its md5 is the depth-cache version). Offline versions: `tools/stereo_fix.py`, experiments `tools/exp_align.py`, `exp_negdisp.py`, `exp_fix.py`, `exp_shift.py`.

**What was found (debugging the far-trees-read-as-near frames 307/312/367/371/437 of `20261214_135830_walk-9`).**
- After rectification the left and right pictures are not aligned in time: up/down they differ by a few pixels (std ~3.6 px, up to 15 px, more than 1 px in 69 % of sampled frames), and sideways the whole picture is shifted in about 60 % of sampled frames (median 7 px, up to 27 px). A shifted far object has a NEGATIVE disparity. Plain SGBM searches from 0 upwards, so the true match is outside its range and it is forced onto a wrong, NEAR match: red on far trees.
- The shift changes from frame to frame (0-27 px), so it is not a calibration error. The two cameras free-run and are read one after the other (`nav/app.py` `capture_loop`). `tools/sync_check.py` (nav stopped) measured about 6 ms between the frames of a pair with a different capture method; the live vest reports `pair_gap_ms` about 66 ms, steady. 66 ms of skew while walking or turning easily gives 10-20 px of shift. That is the main suspect; pairing frames by `SensorTimestamp` has NOT been done.
- The vest's own raw stereo already gives the near values on those frames (share of valid pixels nearer than 2 m: frame 367 54 %, 437 67 %, 371 23 %). Smoothing only spreads them. RAFT shows these frames as almost entirely far (disparity < 1 px), but RAFT can be wrong too.

**Shift fix.** Search from -32 px (full-size units), measure the shift on the matcher's own output, remove it. Trusted only when >= 30 % of matched pixels are negative (a real scene has none), else shift = 0; capped at 40 px; median of the last 3 frames. A wrong shift can only make things look NEARER (false alarm), never hide an obstacle. First estimator over-corrected the far building in frame 265 (18 % -> 85 % near); the live version is stricter (265 back to 17 %); the `/comparison` panels still use the first estimator.
Offline result on the tree frames (share nearer than 2 m): 367 61 % -> 7 %, 433 79 % -> 3 %, 437 62 % -> 36 % (still high, blurriest frame); 307 0 -> 6 %, 312 1 -> 16 % (went the wrong way). Frames 265, 185, 233, 449 went nearer (18->85, 10->40, 20->45) - cannot tell whether correct or over-correction. Correcting only the vertical offset helped little (frame 200: 63 -> 53 %).

**Smoothing.** Edge-aware weighted-least-squares filter (opencv-contrib `ximgproc`, lambda 8000, sigma 1.5) guided by the left picture; fills gaps and gives a smooth, RAFT-like map. Filled areas are guesses, not measurements. The confidence threshold was REMOVED on request (everything the filter produces is shown), so on far trees it spreads wrong values into bigger red patches.

**Switches.** Main-page buttons "Shift fix" and "Smoothing" (endpoints `/stereofix?on=0|1`, `/smooth?on=0|1`; env `STEREO_FIX=1`, `STEREO_SMOOTH=1`); both default OFF. If the new matcher fails the vest falls back to the plain matcher and shows the error (`fix_error`). Smoothing needs opencv-contrib. Recordings store `stereo_fix`, `smoothing`, `shift_px`, `neg_frac`, `pair_gap_ms` for every frame and the matcher flags in `meta.json`.
At `STEREO_SCALE=1.0` the first version did nothing (full-size matching skipped the hook the switches use); fixed in `nav/depthfix.py` (80-disparity grid when there is no reduced grid) and tested on saved frames.

**Cost.** Benchmark on saved frames (vest stopped), depth ms per frame: off 22, shift fix 24, smoothing 33, both 38. Live fps at half-size matching: off 10.0, fix 9.1, both 7.3; at full-size matching: off ~5.5, fix ~3.8, both ~2.2.

**Through the vest's 3-frame rule** (`tools/hailo_raft/add_prev_*.py`, four extra frames, each with its 4 earlier frames, no earlier history): RAFT-on-Hailo cues in 265 and 233 never reach 3 frames (rejected as it should); 185 gives the same steady cue as raw stereo (beeps from 182); 449 sees something close in 4 of 5 frames but it flips left/right (+9, +23, -23 deg) so the 20-degree direction buckets never build 3 hits (silent; not steady). Shift fix + smoothing produced no cue in any of the four windows, including 185 and 449 where raw stereo has one. Four short windows, no ground truth: steadiness, not correctness.

**Not verified:** a live walk with the switches on; whether pairing frames by timestamp removes the shift.

## 28. Full-size matching (`STEREO_SCALE=1.0`) and RAFT-on-Hailo live button

**Resolution facts.** The sensors give 1640x1232 (used for calibration pictures and 8 MP tests). Live capture uses the 656x492 stream the sensor chip scales down for free. Until now the matcher halved that again (328x246, `STEREO_SCALE=0.5`, the default since the Dec 14 speed-up) and stretched the depth back up. Half-size matching: ~11 ms per frame; 656x492 matching 65-75 ms. The Dec 13/14 notes record 14 false-alarm frames at full-size against 27 at half-size over the 8 labelled walks, with no missed obstacles in either.
**Current live setting:** a systemd drop-in `/etc/systemd/system/nav.service.d/stereo_scale.conf` sets `STEREO_SCALE=1.0` (user-requested test). Result: 4.6-5.7 fps instead of 10-12, latency up, a cue takes about twice as long to start. Reverting: delete the drop-in, `sudo systemctl daemon-reload`, `sudo systemctl restart nav`. Not yet decided by the user; half-size is recommended. Full-size matching alone does not fix the sideways shift (section 27).

**RAFT on Hailo as a live option.** `nav/depthfix.py` `sd.raft` (a `HailoRaft` from `tools/hailo_raft/pi_raft.py`, loaded at startup onto the same VDevice as the detector). Button "RAFT on Hailo" next to "Smoothing", endpoint `/raft?on=0|1`, `/status` has `raft`, `raft_available`, `raft_error`, `raft_ms`. Pressing it turns shift fix and smoothing off (one depth source at a time). Falls back to plain stereo on an error, or automatically when frames take > 1.5 s three times in a row. Measured live (full-size matching): about 2.0-2.5 fps, 370 ms on the chip per frame; the detector kept delivering objects (two chairs, no errors; rate not measured); about 800 MB RAM free. Off by default.
Live fps table (full-size matching): normal 5.5, shift fix 3.8, fix + smoothing 2.2, RAFT on Hailo 2.0-2.5.

## 29. The /comparison page family

Served by `nav/app.py` / `nav/review.py` from `captures/comparison/` (plain file names only; not in git). Built by scripts in `tools/hailo_raft/` and `tools/`:
- `/comparison/` - 22 frames (18 of `20261214_135830_walk-9` plus 4 extra frames 265/185/233/449; tree frames 307, 312, 367, 371, 437 tagged "should be silent"). Panels per frame: rectified left, depth from RAFT float on the PC, RAFT on the Hailo, difference, vest raw stereo, raw stereo with sideways shift fixed, shift fixed + smoothing (WLS), previous-frame neighbours (3 frames, `*_pfix`, `*_hailo`), and a section "Newer stereo networks" (LightStereo-L, Fast-FoundationStereo speed and large). Median Hailo-vs-PC difference per frame is printed (good frames 0.5-0.6 px; bad: frame 170 ~20 px, 437 ~11 px, 220 4.7 px, 371 4.4 px). Generators: `make_comparison.py`, `add_raw_stereo.py`, `add_fixed.py`, `add_fixed_wls.py`, `add_wls.py`, `add_prev_fixed.py`, `add_prev_hailo.py`, `tools/add_newmodels.py`.
- `/comparison/8mp.html` - 8 MP (full sensor) captures taken with `tools/capture_8mp.py` (nav stopped, cameras opened at 3280x2464; the pictures contain the user - keep local), run through raw stereo and RAFT (`run_8mp.py`, `run_8mp_full.py`). Higher resolution did not fix the blur or the tree cases.
- `/comparison/fastsam.html` - FastSAM segments; click a segment to see its distance from vest stereo, RAFT on PC and RAFT on Hailo; sliders for "how close counts as a beep" and corridor width (simplified rule: distance + sideways position only). `tools/make_fastsam_page.py`, `tools/sam_labels.py`, `tools/seg_cues.py`. FastSAM ran offline on the PC only.
- `/comparison/indoor.html` - 13 frames from the Dec 12-13 office walks (open office, chair ahead, whiteboard in path, dark corridor, still chair): left, vest raw stereo, LightStereo, FFS speed, FFS large (no RAFT: its frame numbering differs). `tools/newmodels/indoor_prep.py`, `indoor_raft.py`.
- corridor page - corridor frames, same panels (requested later).
- `/comparison/video_comparison.html` - walk depth videos (section 24), blur-hold demo (section 25), exposure-cap walks (section 30).
Colours everywhere: turbo, red = near, blue = far, 0.4-10 m log scale, grey = no distance (vest ignores disparity < 1 px and > 77 px).
Caveat on all pages: no ground truth; the pages show how maps look and how far one differs from another.

## 30. Newer walks recorded with the exposure cap, and their depth videos

Recorded by the user with the cap on at 16 ms (`expo_stats.py`), nav at full-size matching (4.7-5.1 fps). There is NO walk with the cap off, so the cap's effect on blur cannot be judged from them.
| Walk | Scenario / place | Frames | Gain (median) | Blur-gate share | Sharpness (median) |
|---|---|---|---|---|---|
| `20261216_161205_walk-1-left` | left_obstacles, dark indoor corridor | 382 | 9.8 | 21.5 % | 31.1 |
| `20261216_161457_walk-2-left` | left_obstacles, glass doors | 356 | 9.5 | 19.1 % | 38.0 |
| `20261216_161723_walk-3-left` | left_obstacles, garden stone path (outdoors) | 282 | 9.5 | 29.4 % | 17.8 |
| `20261216_163705_walk-outside` (first 90 s used) | outside | 584 (125 s, 4.67 fps) | 5.8 | 3.6 % (whole walk) | 38.2 |
| `20261216_164154_walk-2-outside` | outside | 414 (81 s, 5.09 fps) | 3.8 | 19.3 % | 28.2 |
Shutter was 16 ms for every frame in all five. Videos: `tools/newmodels/walk_depth.py` (RAFT float and FFS 96-disparity / 4-step, raw, every 2nd frame, 5 threads) then `walk_video.py`, published with `tools/publish_videos.py` (see section 24). Frames viewed: dark corridor (RAFT has patchy holes on the left; FFS smoother), glass doors ~1 m (smooth slope in both), stone path with pots and a low wall (both plausible). Playback ~2.3 fps (depth every 2nd frame). The user's three "indoor" walks include one outdoor walk; titles use "Left obstacles".
Recommended A/B recording plan for judging the cap (given to the user, not yet done): same route, alternate cap off / on (swap order), 60-90 s each; at least 4 pairs (only ~10-point drops in blurred share detectable), 8 pairs better (~6 points; between-repeat SD ~4-5 pp); main test off vs 16 ms plus ~4 walks at 8 ms (2 bright, 2 shaded); mix shade / corridor / bright sun.

## 31. Matcher and segmentation survey (offline, 20-core PC; counts, NOT accuracy)

All numbers below come from the same beep rules run on each depth source (`tools/matcher_lib.py`, `matcher_pool.py`, `matcher_merge.py`, `matcher_report.py`, `tools/raft_*.py`, `tools/sam_merge.py`). The 8 "labelled" walks' labels are coarse and their distances come from the vest's own stereo, so this favours stereo. The user stated repeatedly that walks are NOT fully labelled: treat these as how each method behaves, not as accuracy.
| Method | False alarms on clear frames (of 550) | Missed obstacle frames (of 81) | Tree frames silent (of 5) |
|---|---|---|---|
| Vest stereo (SGBM) | 3 (0.5 %) | 10 (12 %) | 0 |
| RAFT-Stereo realtime (float) | 6 (1.1 %) | 12 (15 %) | 0 |
| BANet-2D, SceneFlow weights | 254 (46 %) | 10 | 0 |
| BANet-2D, KITTI weights | 378 (69 %) | 10 | 3 |
| HITNet (TinyHITNet port) | 384 (70 %) | 12 | 0 |
BANet needed the two cameras' colours normalised first (otherwise SceneFlow weights fail completely) and its beep distances were less exact (median 15 cm off vs 2 cm). Dense smooth networks may simply not suit rules tuned for sparse SGBM; not retested with tuned rules.
- **RAFT over all 32 walks (9,445 frames):** stereo beeps on 1,881 frames, RAFT on 2,581; both on 1,527, only stereo 354, only RAFT 1,054. RAFT always returns a depth, stereo leaves 25-50 % of near pixels empty. Depth difference at 0.3-2 m: median 11-45 %; of the pixels stereo puts at 0.3-1.0 m, RAFT says >= 1.5 m for 36.5 %. 30 hand-judged frames: both 16/30, different frames wrong. Decision: not better than vest stereo on these recordings; RAFT cannot run in the vest at full speed.
- **FastSAM "one distance per segment" rule:** SGBM and RAFT miss 54 of 81 obstacle frames (vs ~10-12 without), false alarms 1/550; tree frames wrongly beeping: SGBM 3, RAFT 2, BANet-KITTI 0, BANet-SceneFlow and HITNet 2 (without segments 5, 5, 2, 5). Helps trees, loses most real obstacles; needs tuning; not on the Hailo.
- **LightStereo-L (24 M parameters, official weights, PC 0.6-0.9 s per frame):** share nearer than 2 m on tree frames 307 0 %, 312 1 %, 367 28 %, 371 14 %, 437 32 % (reads the trees as near on 437). No licence file (all rights reserved).
- **Fast-FoundationStereo (NVIDIA research weights; PC 1.3-1.6 s speed model, 2.4 s large):** much smoother maps; nearer than 2 m: 307 1 %/0 %, 312 5 %/11 %, 367 45 %/38 %, 371 29 %/19 %, 437 18 %/12 % (speed/large). On 437 62-70 % of the picture is grey and median disparity ~94 px: suspect. ~6 % of pixels above 80 px shown grey.
- **Pip-Stereo:** no public code or weights found; nothing run.
- **Cheaper FFS settings (PC, 6 frames, change vs full model):** full (192 disp, 8 steps) 1.44 s; 96/8 0.96 s, 0.75 px; **96/4 0.80 s, 1.27 px (used)**; 96/2 0.71 s, 1.72 px; half-size 0.33 s, 2.9 px (visibly wrong on trees).
- **Hailo model zoo (Dec 13):** StereoNet 196 ms (5 fps; near chair read far) rejected; SCDepthV3/FastDepth/Depth Anything V2 small are relative-depth only; YOLOv11s/m and YOLOv8m no gain and slower, keep YOLOv8s; Cityscapes segmentation useless indoors. Other Hailo + CPU candidates listed but untested: StereoNet (forum report ~800 ms), LightStereo (2D conv only).
- **Depth Anything V2** relative-depth maps were generated for walk frames on request (neural depth for the fusion check).
- **Conclusion given to the user:** stereo is still the right near-range tool (3/550 false alarms); foliage, blur and glare break every matcher; a 60 mm baseline gives only ~3 px of disparity at 10 m. Next evidence needed: tape-measure ground truth at 0.5/1/2/3 m.

## 32. Review pages (/review) and the reference labels

`tools/build_review.py` builds `captures/review/` (not in git); `nav/review.py` serves it (`tools/review_server.py` serves only the review page while nav is stopped). Pages: Raw stereo and Fusion (`#fusion`) sides, each with FP, FN, TP, Hidden (blurred) tabs, per-walk table, thumbnails (red = pixels that made the sound, yellow = candidate dropped later, green = reference obstacle outline, drawn for all 32 walks including the 8 hand-labelled), frame popup with left/right/neural depth and three verdict buttons (Ground truth correct / wrong / Clear verdict; marks are shared between Raw and Fusion).
Reference v2: stereo splits real objects into fragments, so pieces within 25 px are grouped before the size test; persistence tolerates camera motion; blurred frames are excluded; "TP" requires spatial overlap, not only timing. 32 walks: 1,133 TP, 565 FP, 31 FN, 6,430 quiet frames (older: 979/919/13). Raw vs Fusion (neural check) over 32 walks: TP 979 / 883, FP 450 / 250, FN 43 / 142, Hidden 944. Most frames the neural check silenced were bright windows or far walls that the automatic reference had wrongly counted real (sample of 12 of 41).
The reference is a PROXY built from the vest's own stereo; only the 8 hand-labelled walks (`20261212_*`) have real labels, and the user states even these are inaccurate. On 22 hand-judged frames the reference agrees with me on 16 (small set, possibly tuned to it).

### 32.1 /review rebuilt on RAFT (2026-12-16)
The page lists only the five exposure-capped walks (16 ms shutter on every frame). The prediction is RAFT-Stereo's: the vest's own logic (cue finder, levelling, arbiter) run on the RAFT depth, blur gate off, every recorded frame since 2026-12-18 (first 90 s of walk-outside; RAFT was first run on odd frames only, then on the even frames too). A frame where that makes a sound is RAFT positive and, as agreed, is taken as ground-truth positive, so it starts as TP. The buttons are "Prediction right / wrong" (saved in `captures/review/gt.json`): positive + wrong = FP, silent + wrong = FN. Silent frames are behind the "RAFT silent" button. The RAFT depth is raw (same as the depth videos): the vest's temporal filter, made for the stereo matcher, was measured to make RAFT patchy and is NOT applied. Note the recordings were made with the live RAFT switch off; raw stereo is not used on this page. Counts only, not accuracy. Builder: `tools/build_review_raft.py` on the PC; old data is in `captures/review_old_20261216/`.

## 33. Hailo-10H note (answer, unverified)

The Fast-FoundationStereo port on the Hailo-8 failed for four reasons, none of them a missing operator name: 3D convolutions (compiler says OK but reads the 5-D volume wrongly: emulator max difference 2.5 on values ~0.3; rewritten as 2-D layers with depth folded into channels, stride-1 layers match to 1e-6, strided/transposed never written); the transposed (cross-covariance) attention blocks of the feature network (failed to parse; rewritten, 766-layer network parses, float emulator matches to 1e-5, int8 calibration never finished); the correlation lookup is a gather and stays on the Pi CPU (~250 ms in C with 4 steps, ~0.6 s numpy); speed (one (3,3,3) layer 257 ms vs (1,3,3) 18 ms because it spills to DDR; >= 3 such layers, so ~1 fps). Hailo-10H: no official per-operator table found; 40 TOPS INT4 / 20 TOPS INT8, own DDR link (may ease the spill, my reading); forum reports of attention problems with DFC 5.x; gather probably still CPU. Needs the 10H compiler and user guide to settle.

## 34. Walk guidance videos (2026-12-17)

`tools/make_walk_videos.py` makes one video per exposure-capped walk with the vest's sound as the audio track; `tools/publish_walk_guidance.py` puts them on `/comparison/walk_guidance.html`.

- **What is in a video.** Camera frame | obstacle detection (red = makes a sound, yellow = seen but silent) | depth map, a LEFT / BOTH / RIGHT indicator, a timeline of when it beeps, and the audio.
- **How the audio is made.** The depth model's maps go through the vest's own logic (`tools.replay.rerun`: cue finder, levelling, gate, steer, arbiter, blur gate off), and the resulting audio cues are fed to the same `nav.audio_daemon.Engine` that the vest uses, stepped in 20 ms blocks on the recorded timestamps. Beeps only (spoken lines are dropped in the published set).
- **Variants** (4 per walk, 20 videos): RAFT-Stereo (`<walk>_guidance.mp4`), Fast-FoundationStereo (`_ffs_guidance`), and each of them fused with Depth Anything V2 (`_raft_da_guidance`, `_ffs_da_guidance`): a beep needs the stereo model and the relative-depth model to both put the obstacle in the nearest 35 % (`NEURAL_GATE=1`, `NEURAL_PCT=65`).
- **Depth coverage.** RAFT on every recorded frame; Fast-FoundationStereo on every second frame (the other frames repeat the previous depth, so the panel title says which frame the depth is from).
- **Caveats.** Offline PC depth, not the live vest. No ground truth. Beep counts per variant are in [EVALUATION.md](EVALUATION.md) and are counts, not accuracy.

## 35. Left-edge blind strip fix (2026-12-18)

**Symptom.** Frames marked "prediction wrong" on the review page beeped for a 0.5-0.6 m object that was only a strip of picture at the left edge.

**Cause.** A left-image pixel at column `u` with disparity `d = f*B/z` has its partner at column `u - d` in the right image. When `u < d` the partner is outside the right picture; the network has nothing to match and guesses "very near". The same happens with any stereo network, not only RAFT.

**Fix.** `Geometry.project` (`nav/hazards.py`) treats pixels with `u < f*B/z + EDGE_MARGIN_PX` (4 px) as no value (NaN), so they cannot become obstacle pixels. `Geometry` now keeps `self.u` and `self.fB`.

**Effect (counts).** Of 14 frames marked wrong, 11 stopped sounding. Over the five exposure-capped walks, beeping frames: walk-1-left 178 -> 163, walk-2-left 179 -> 169, walk-3-left 160 -> 160, walk-outside 125 -> 88, walk-2-outside 145 -> 117; 111 frames lost a beep and 21 gained one (sampled: door frames and railings at the edge). Four of the 15 frames that were looked at were not fixed: two where both models agree the object is about 0.35 m away, one still sounding at 0.8 m, one where RAFT says 0.57 m and Fast-FoundationStereo about 3 m.

**Not tested.** Whether a real, very close object at the extreme left edge is now missed for a moment on a live walk. `/review` was rebuilt on all frames with this fix; the previous builds are not kept in the repository.

## 36. Live vest on RAFT-Stereo (2026-12-18)

The service now starts with RAFT-Stereo on the Hailo-8 as its depth source (`RAFT_START=1`), the 16 ms exposure cap (`EXPO_CAP=1`) and the blur gate off (`BLUR_GATE=0`), i.e. the settings of the RAFT review page (section 32): raw RAFT disparity with the same invalid limits and no temporal filter, the vest's own cue logic, the left-edge fix. Measured live: ~2.0 fps, ~0.37 s per RAFT frame, latency ~0.5 s. Differences from the review that cannot be removed on the Pi: the review judged every 2nd recorded frame at ~10 fps, the vest sees a new frame every ~0.5 s; RAFT on the chip is int8, so far-tree frames still differ from the PC float RAFT by 1-3 px median (section 28). `nav/depthfix.py` no longer falls back to stereo matching by itself: a RAFT error gives that frame no depth, the watchdog says 'Depth unreliable', RAFT is retried next frame. The RAFT button turns it off by hand (then stereo matching runs). Not verified: how the vest behaves while walking at this frame rate.

## 37. Depth Pro 2 Small: preparation for the Hailo-8 (2026-12-22, not compiled yet)

Apple's Depth Pro 2 (November 2026; 24M to 872M parameters; weights research / non-commercial only). For one picture the Small model is a ViT-S/16 (DINOv3) plus a DPT decoder; its separate focal-length model is not needed with a calibrated camera (`metres = (537/656) / output`). `tools/hailo_depthpro2/export_dp2s.py` writes fixed-size ONNX files (256x192, 384x288) that match Apple's model to 2e-6. `make_calib.py` makes the calibration pictures; `compile_dp2s.py` is the compile step for the x86 PC and **has not been run** (PC unreachable). Not known until it runs: whether the parser takes it, how much int8 costs, the speed on the chip. Float model on 35 frames of the 2026-12-20 walks vs RAFT (agreement, not accuracy): median ratio 1.52, middle 80% of frames 0.86 to 5.7; the maps look cleaner than RAFT's, and where they disagree it has not been measured which is right. Weights, ONNX and calibration pictures live in `models/depthpro2/` and are not in git. The original Depth Pro (1.9 GB checkpoint) was not attempted.

## 38. Depth Pro 2 Small on the chip and live (2026-12-22 to 23)

This replaces the "not compiled yet" state of section 37. Depth Pro 2 Small was compiled for the Hailo-8, retrained to tolerate the chip's rounding, and made the live depth source (build `dk1`, about 14 pictures/s on the chip; the dashboard button switches back to RAFT-Stereo). Full method, measurements and negative results: [the paper](../paper/depthpro2_hailo/main.pdf). Code: `nav/depthpro.py`, `tools/hailo_depthpro2/`.

- Errors are measured against the full-precision model, **not against true distance**.
- On 292 frames outside training, typical error: `p9` (not retrained) 9.5 %, `dk1` 5.3 %. On rare frames every build is still more than 50 % off.
- Rotated builds gave nonsense in the dark until dark pictures were added to the range-setting set.
- The staircase detector needs RAFT depth, so it is off while Depth Pro 2 is on.
- Not yet tested on a walk.
