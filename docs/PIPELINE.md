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
* **`/review`:** every recorded walk re-run through the *current* code and sorted into **TP** (sound with a real obstacle within ±3 frames), **FP** (sound, no obstacle) and **FN** (obstacle, no sound); thumbnails show the left image with the pixels that made the sound in red and the reference obstacle outlined in green. Filters: class, scenario, walk, marked/unmarked; click a frame for the large overlay plus the raw left/right camera images, and mark it **Real obstacle here / No obstacle here** — marks are stored in `captures/review/marks.json` and immediately re-sort the frame (sound + real → TP, sound + none → FP, no sound + real → FN). Built by `python3 -I tools/build_review.py [walk ...]` (about 1 min per walk; rebuild after changing detection code); served from `nav/review.py` (`/review`, `/review/index`, `/review/img`, `/review/mark`). **Reference:** walks `20261212_*` use their hand-checked `annotations.json`; all other walks use an automatic non-causal reference (5-frame median depth, level-corrected geometry, solid mass ≥ 1200 px within 1.0 m and ±1.0 m sideways) which is a *proxy* — it shares the stereo sensor with the system and can be wrong in either direction, which is exactly what the marks are for. Thumbnails: every FP and FN (capped 160 per walk, evenly spread) and up to 40 TP per walk; the counts in the table are exact for all frames. Walks with an `analysis_window.json` are cut to that window.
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
