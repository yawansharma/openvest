# OpenVest navigation prototype — project report

Research prototype of a wearable navigation aid for blind people on a Raspberry Pi 5 (2 GB) with two IMX219 cameras (60 mm baseline) and a Hailo-8 NPU.
**It must not replace a cane or guide dog.** The real-time path fails loudly (spoken/visible warnings), never silently.

## 1. System
| Stage | Where | Notes |
|---|---|---|
| Capture | `nav/app.py` `capture_loop` | two 656x492 streams (+ 1640x1232 for calibration), 180 deg flip, left=cam1, right=cam0 (matches the saved calibration) |
| Depth | `nav/depth.py` | rectify, OpenCV SGBM (max_disp 80, min range ~0.41 m), pixels pinned at the search limit invalidated, temporal disparity filter |
| Hazards | `nav/hazards.py` | corridor +-0.6 m, range 1.0 m; blob test + solid-mass test (`_solid`); un-levelled guard (`unlevelled_filter`); floor/step analysis (`nav/floor.py`) |
| Decision | `nav/arbiter.py` | confirmation (>=2 hits inside 1 m, >=3 beyond), Steer ("move left/right"), Stop, Gate, speech policy |
| Sound | `nav/sound.py`, `nav/audio_daemon.py`, `nav/speech.py` | three-position beeps (left earbud / both / right earbud), steer and stop sounds, short speech |
| NPU | `nav/detector.py` (YOLOv8s), `nav/reldepth.py` (Depth Anything V2 small) | one scheduled VDevice shares the chip; detections are shown but do NOT drive hazards |
| UI | `nav/dashboard.py` (:8080), `nav/recorder.py` (`/record`), `nav/calibpage.py` (`/calibrate`) | live views, recording/playback/delete, calibration capture |
| Safety | `nav/app.py` | camera/NPU/power/thermal watchdogs, "Low power supply" and "camera dead" warnings |

Timing on the Pi (raw stereo mode): ~5.3-5.5 fps, depth ~100 ms, zones ~30 ms, policy ~14 ms, latency ~170-190 ms (target <150 ms, plus Bluetooth).

## 2. Evaluation tooling (`tools/`)
- `nav/recorder.py` / `/record`: record walks (scenario tag only: clear_indoor, obstacle_ahead, pass_beside, mixed), pause/stop, play back, delete.
- `tools/autolabel.py`: infers reference labels from the saved frames (5-frame median depth, solid mass in the corridor) -> `annotations.json`.
- `tools/annotate.py`: 3x3 review sheets with depth tint, decisions and yaw.
- `tools/replay.py --rerun`: re-runs saved frames through the CURRENT code; frame-level score (false-alarm frames = sound with no reference obstacle within +-3 frames; missed = obstacle frame with no sound). Per-walk depth cache.
- `tools/evalall.sh`: score every walk.
- `tools/relcache.py`, `tools/jitter.py`, `tools/stillbench.py`: neural-depth cache and temporal-noise measurements.
Labels come from the same depth sensor, so they are partly circular; treat scores as regression tests, not ground truth.

## 3. Results on the 8 recorded walks (one dim office, handheld, camera never levelled)
False-alarm frames before -> after the two fixes (frame level), missed obstacle frames 0/86 both times:
clear walk 47% -> 4%; obstacle-ahead walks 5/27/22/84% -> 0/0/0/10%; pass-beside 47/37/56% -> 5/1/2%.
Root causes: (1) 22% of obstacle readings were the stereo search limit (failed matches) -> invalidate disparity near `max_disp`; (2) thin speckled edge strips passed the blob test -> require one solid connected mass (>=2500 px, scaled with distance).
Caveat: thresholds were tuned on the same walks; the remaining clear-walk events are two real near objects (0.8 m, 0.9 m) and one blurred frame.

## 4. Experiments (what was tried, what was decided)
| Experiment | Result | Decision |
|---|---|---|
| Hailo zoo: StereoNet | 196 ms/frame, 5 fps benchmark, near chair (0.5 m) read as far | rejected |
| Hailo zoo: SCDepthV3 / FastDepth / Depth Anything V2 small | relative depth only, no metric scale (3-34 ms) | not used alone |
| Hailo zoo: YOLOv11s/m, YOLOv8m | no accuracy gain, 2-3x slower; YOLO26 has no on-chip NMS | keep YOLOv8s |
| Hailo zoo: Cityscapes segmentation (SegFormer-B0, DDRNet) | office labelled building/car/train; chairs not found | unusable indoors; no ADE20K/NYU model for Hailo-8 |
| Hybrid depth: stereo + Depth Anything (`StereoDepth.fuse`) | maps look cleaner (holes filled, solid silhouettes); misses 0/86 (after curve fit + keeping big disagreeing masses); false alarms 14 -> ~24 on the walks; on a clean still clip fusion gives no steadiness gain (0.16 px with or without), the net alone is as steady as filtered stereo (0.20 px) but has no metric scale of its own | available as runtime option (default OFF) |
| Stereo block size 7 / pre-blur | false alarms 14 -> 22 / 20 | rejected |
| Left/right brightness equalisation (`STEREO_PHOTO=local`) | false alarms 14 -> 6 on the walks, BUT misses obstacles on 2 walks (15/19, 8/8); no benefit on the clean still clip | rejected for live use (env switch only) |
Finding on jitter (clean still clip, chair ~1 m ahead, `tools/stillbench.py`): disparity noise is already small (raw 0.23 px, filtered 0.16 px, ~5 mm at 1 m); the nearest distance ahead varies by 1.1 cm std and nothing switches. Remaining visible jitter = holes switching on/off (~2% of pixels per frame) and occasional jumps; fix candidate = stationary-aware temporal filter. The two cameras auto-expose independently (6-20% brightness difference seen on one clip) - sync only if a clip shows it matters. NOTE: `cv2.phaseCorrelate` has a constant 0.5 px bias; subtract it before registering frames.

## 5. Operating the system
- Service: `nav.service` (systemd). Dashboard `http://<pi>:8080/`, recorder `/record`, calibration `/calibrate`.
- Depth mode: dashboard button or `GET /depthmode?m=raw|fusion`; default `raw`; env `DEPTH_MODE`. Fusion falls back to raw automatically (error or weak fit) and reports `fusion_error`.
- Camera config env: `CAM_FLIP` (default 1), `CAM_LEFT` (1), `CAM_RIGHT` (0). Do not change without recalibrating (verified: original orientation fits the calibration with 0 px row error).
- Evaluate a code change: `tools/evalall.sh` (one process, niced). Acceptance: missed obstacle frames must stay 0.
- Calibration results, recordings, `mount.json` and logs are NOT in git (`.gitignore`).

## 6. Known limits and next steps
- No IMU; range 1 m gives <1 s warning at walking speed; latency above target; not validated by ear on the earbuds; one room, night only.
- Power: kernel logs undervoltage events under load (supply sags) and the Bluetooth earbuds do not auto-reconnect after a reboot. Fix both before field trials.
- Next: still-camera clip for jitter work (auto-exposure lock/sync, asymmetric temporal filter), vertical-plane (wall/pole) detection from stereo, instance masks + stereo distance for known objects, held-out walks in other rooms and light, motion-blur gating.
