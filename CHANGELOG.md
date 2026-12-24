# Changelog / change log of this device (Pi 5, stereo IMX219)

## 2026-12-11
- Depth Pro 2 Small prepared for Hailo-8 (2026-12-22): fixed-size ONNX export matching Apple's model, calibration pictures, compile script (not run, PC unreachable). `tools/hailo_depthpro2/`, PIPELINE section 37. The live vest is unchanged.
- Live vest now starts on Depth Pro 2 Small (dk1) on the Hailo-8 (2026-12-23): `DP2_START=1` in `/etc/systemd/system/nav.service.d/zz_dp2_start.conf`; model file `models/depthpro2/live.hef`. The staircase detector needs RAFT depth, so it is OFF while Depth Pro 2 is on. If the model cannot load, the vest says so aloud and uses RAFT. Not yet tested on a walk.
- Live vest now starts on RAFT-Stereo on the Hailo-8 (2026-12-18): systemd drop-in a systemd drop-in sets `RAFT_START=1`, `EXPO_CAP=1` (16 ms shutter cap) and `BLUR_GATE=0` (the settings of the RAFT review walks). Measured live: about 2.0 frames per second, about 0.37 s per RAFT frame, latency about 0.5 s (stereo matching gave about 5.5 fps). Stereo matching is NOT used as an automatic fallback any more: if RAFT fails on a frame, that frame has no depth and the existing 'Depth unreliable' warning sounds; RAFT is retried on the next frame. The RAFT button can still switch to stereo matching by hand.
- Left-edge blind strip fix (2026-12-18): a left-image pixel closer to the left edge than its own disparity has no partner in the right image, so the stereo depth there is a guess and it guesses 'very near' (RAFT-Stereo, but also any other network). `Geometry.project` (nav/hazards.py) now treats those pixels as no-value. Of 14 frames marked 'prediction wrong' on the review page, 11 stop sounding; over the five exposure-capped walks 111 beeping frames go silent and 21 start. The /review page was rebuilt on every recorded frame (RAFT now also run on the even frames).

- Walk guidance videos with beeps only, Fast-FoundationStereo variants and Depth Anything V2 fusion variants (2026-12-18): 4 videos per walk, re-rendered after the left-edge fix (`docs/PIPELINE.md` section 34). Documentation overhaul: README, `docs/ARCHITECTURE.md`, `AUDIO.md`, `EVALUATION.md`, `OFFLINE_TOOLS.md`, `HARDWARE.md`, `FAQ.md`, `ROADMAP.md`, `SAFETY.md`, `CONTRIBUTING.md`, demo clips and figures in `docs/media/`.
- Walk guidance videos (2026-12-17): `tools/make_walk_videos.py` (PC) makes one video per exposure-capped walk: camera | obstacle detection | RAFT depth + audio track from the vest's own audio engine run offline (beeps + spoken words) on RAFT-based decisions (blur gate off); `tools/publish_walk_guidance.py` puts them on /comparison/walk_guidance.html. Offline PC RAFT, not the live vest; no ground truth.
- Problem: `camera_auto_detect` found no cameras at boot (cables/sensors fine; overlay never loaded).
  Note: i2c-13/14 are HDMI DDC buses, NOT camera buses; scanning them is meaningless.
- Fix: `camera_auto_detect=0`, `dtoverlay=imx219,cam0`, `dtoverlay=imx219` in /boot/firmware/config.txt
  -> scripts/01_setup_cameras.sh
- Packages for calibration -> scripts/00_install_deps.sh
- Verification -> scripts/02_verify_cameras.sh
- Local-only (not scripted): passwordless sudo via /etc/sudoers.d/claude-nopasswd (experimental disk only).
- Camera 0 = i2c@88000 (CAM0 port... verify which is physically left), camera 1 = i2c@80000.
- Specs from Waveshare added: docs/camera_specs.md (baseline 60 mm, f=2.6 mm).
- Added calibration/make_checkerboard.py + checkerboard_9x6_25mm.pdf (A4 landscape, 10x7 squares, 25 mm, 9x6 inner corners).
- Added server/camera_server.py (MJPEG, port 8080) + systemd unit; installer scripts/03_install_camera_server.sh. NOTE: service holds both cameras, so rpicam-* tools fail while it runs (sudo systemctl stop camera-server first). Printed checkerboard scaled to 94% (50mm ruler -> 47mm): square = 23.5 mm.
- Orientation fix: ROTATE=180 (hflip+vflip) in server. Left/right determined from frames: LEFT = cam 1, RIGHT = cam 0 (calibration/config.py).
- Installed python3-opencv/numpy (apt). Server gained /calibrate page, /api/check, /api/capture (saves lossless PNG pairs to captures/calib/).
- calibration/calibrate.py computes intrinsics/extrinsics/rectification -> calibration/stereo_calib.npz.
- CALIBRATION FINALISED (29 pairs, --drop-worst 3 -> 26 pairs): RMS 0.51 px, epipolar mean 0.30 px, baseline 59.08 mm. Saved calibration/stereo_calib.npz.
  Known limits: board only covered upper-centre of frame, mostly low tilt -> focal length/principal point (cy=540 vs 616) less certain; edges of frame less accurate.
  SQUARE_MM=23.5 unverified (baseline 59.1 vs spec 60 hints at ~23.8). Depth scale may be ~1.5% low.
  Rectification verified visually (features on same rows); SGBM disparity looks sane. To improve later: ~15 more pairs in lower half/edges/tilted, rerun calibrate.py.
- SQUARE_MM set to 23.75 (user-measured). Recalibrated (34 pairs found, 3 dropped = 31 used): see results below; supersedes earlier 23.5 numbers.
- Hailo-8 (AI HAT+ 26 TOPS) detected on PCIe (0001:01:00.0, Gen3 x1). Installed hailo-all (hailort 4.23.0).
  First driver probe failed ("Failed reading device BARs"); fixed by PCIe remove+rescan.
  Driver bug on kernel 6.18: find_vma() without mmap lock -> kernel WARN, DMA map fails. Patched + rebuilt hailo_pci into /lib/modules/<k>/updates/ (scripts/04_setup_hailo.sh).
  STATUS: firmware loads, `hailortcli fw-control identify` OK, but `hailortcli run yolov6n_h8.hef` still gives 0 FPS (no kernel errors). Investigating (try clean reboot; PCIe gen2; page-size note: driver forces max_desc_page_size 4096).
- AFTER REBOOT: Hailo-8 fully working with patched driver. yolov6n_h8.hef = ~469 FPS (hailortcli run). Cameras (both) + camera-server load at boot. Earlier 0-FPS was a stale device state, fixed by clean boot.
- nav/: started navigation pipeline. detector.py (YOLOv8s on Hailo, ~15 ms/frame), depth.py (SGBM on 656x492 lores stream, rows 12%-85%).
  Benchmarks (Pi5, camera-server hogging 1 core): SGBM 820x616 = 3 fps (too slow), 656x492 = 5.6 fps full-frame, 492x369 = 13 fps, StereoBM 820x616 = 32 fps but only 25% valid px.
  Decision: lores 656x492 stream from ISP + SGBM on a row band. Installed espeak-ng (offline TTS). Only HDMI audio exists on this Pi -> need USB/Bluetooth audio for the vest.
- nav/ pipeline complete & running as systemd service `nav` (scripts/05_install_nav_service.sh): lores 656x492 stereo -> SGBM depth (row band) -> zones (left/ahead/right,
  height-window obstacle filter, floor excluded via CAM_HEIGHT_M/PITCH_DOWN_DEG) + YOLOv8s on Hailo -> AlertPolicy -> espeak-ng. ~6.6 fps end-to-end. Watchdog speaks if pipeline stalls.
  LESSONS: (1) forking (subprocess.Popen) from the main process after Hailo init hangs the NPU -> speech runs in a separate helper process (nav/speech_daemon.py) started first.
  (2) Hailo must be closed in order vstreams->netgroup->VDevice; app exits via os._exit after cleanup. (3) nav and camera-server are mutually exclusive (Conflicts=); calibration mode:
  sudo systemctl stop nav && sudo systemctl start camera-server.
  TODO: audio hardware (only HDMI audio exists), floor/drop-off & stairs detection, tune PITCH_DOWN_DEG after mounting, full-res snapshot for text reading (option 3), cloud scene description (optional).
- Bluetooth audio: paired/trusted/connected Bluetooth earbuds -> PipeWire default sink (scripts/06_pair_bluetooth_audio.sh).
  Speech helper now uses pw-play (aplay cannot reach BT). nav.service sets XDG_RUNTIME_DIR=/run/user/1000; `loginctl enable-linger admin` so PipeWire runs at boot.
  Known: if buds are off/out of range at boot, speech goes nowhere -> TODO audible/vibration fallback + status check.
- Speed/CPU: capture, depth, NPU detection now run in parallel threads (single-slot mailboxes, no queue latency); debug image is only drawn/encoded while a viewer
  is connected; SGBM split into 2 parallel strips (99 -> 65 ms; 3-4 strips slower). End-to-end 6.6 -> ~9 fps. Remaining CPU cost is SGBM; NPU/GPU cannot run it
  (NPU = neural nets only; Pi5 GPU impractical from OpenCV). Option for later: neural stereo model on Hailo (unverified availability/accuracy).
- Floor hazards (nav/floor.py): self-levelling (RANSAC floor plane -> camera tilt/height, saved to nav/mount.json via /level, sanity-checked),
  step-up / drop / stairs detection along the walking corridor against the levelled floor; alerts need 2 of 3 frames; OFF until levelled.
  Depth band extended to bottom rows (fps ~8). Verified on SYNTHETIC scenes only (15-20 cm steps/drops found at up to 5% depth noise; no false alarms on flat floor; tolerance ~+-2 deg tilt).
  Reliability: speech helper is never respawned from the main process (fork after NPU init hangs the NPU) -> main exits and systemd restarts; unit uses KillMode=mixed.
- OpenVest guide (docs/OPENVEST_PLAN.md): added nav/selftest.py, nav/sound.py (ITD/ILD spatial beeps), watchdog (vision lost <0.5 s measured 0.23-0.42 s with fake blind;
  depth-quality, thermal/undervolt/low-fps warnings; hazards suppressed while lens covered), noise-aware thresholds (sigma_h = 0.015 r + 0.01; obstacle > 0.15 + 2.5 sigma_h).
- Evaluation dashboard (nav/dashboard.py, served by nav/app.py on :8080): live raw L/R, depth map, decision overlay (red = counted as obstacle), zone bars vs thresholds,
  top-down view, objects, floor hazards, per-stage timing + frame age, active sounds table, decision/command log, mute / speech-level / levelling / sound-audition buttons.
  Streams are only rendered/encoded while a viewer is connected. JS checked with node against live /status (no errors).
- Guide ch.9 sonification replaces spoken hazard alerts: nav/arbiter.py (weights, <=3 cues, alarm >=0.75 severity with hysteresis, 0.6 s hold, identity = kind + 20 deg bucket,
  sparse speech only at speech level 1) + nav/audio_daemon.py (one process mixing spatial cues + speech into ONE pw-cat stream, ITD/ILD panning, beeps duck 35% under speech,
  cues expire after 0.8 s without updates = fail-safe, system triple-pulse driven by the watchdog). Replaces speech_daemon.py. pw-cat needs --raw.
  Verified offline: beep rates match design, L/R levels correct, stale cues silent. NOT verified by ear: earbuds were disconnected (audio went to the Dummy sink).
- Measured: ~6.5 fps, frame age at decision ~175 ms (guide target < 150 ms, plus Bluetooth latency ~150-250 ms); depth ~90 ms, projection ~24 ms, cue extraction ~13 ms.
- False-positive reduction (measured on a scene with NO real obstacles - camera was looking at the ceiling): beeps 30/30 s -> 0/40 s.
  Causes found: (1) stereo mismatch streaks read as 0.4-0.5 m objects; (2) un-levelled geometry makes floor/ceiling look like obstacles.
  Fixes: speckle/blob filter in hazards.obstacle_ok (opening + connected blobs >= 600 px, >= 22 px each side, solid); auto-levelling from the floor RANSAC fit (in memory, each start);
  while un-levelled only things < 1.2 m count and a view dominated by one surface (>25 %) is held back; sounds only for the walking corridor (<= 1.8 m ahead, <= 1.0 m at the sides);
  3-frame confirmation (2 if < 1 m); smoothed distance; speech 'Move slightly left/right', 'Approaching obstacle in N metres, move X', 'Walk straight'.
  Synthetic checks: flat floor and speckle -> no cue; person/chair/box/side object -> detected. Still unmeasured: false-alarm and miss rates on real walks (needs recorded, labelled data + an IMU for gravity).
- Obstacle WEDGE (nav/hazards.py WEDGE, live-adjustable via dashboard sliders / GET /wedge?half=DEG&range=M): an obstacle must be inside +/-half_deg of the camera axis
  AND within range_m (radial). Default +/-20 deg, 2.0 m. Outside the edges or beyond the arc = NOT an obstacle. Flank sectors (+25 deg beyond the edges, <= 3 m) are used only
  silently to pick the free side. Sounds/speech/steering all follow the wedge (Gate, Steer, Arbiter centre band = 0.6 x half-angle).
  Dashboard: radial edges drawn on all four camera panels (exact for any tilt: azimuth planes project to lines radiating from the nadir point), 2 m arc on the floor + far face 0-1.8 m,
  red = counted, blue-grey = looks solid but ignored, top-down view shows the wedge + flanks, zone bars show 'beyond range: ignored'.
  Also: app now logs the traceback when the pipeline crashes (os._exit hid it before -> silent crash loop).
- Dashboard drawing moved off the decision loop (own lowest-priority thread, panels refresh <= 3x/s) and made cheaper (depth colouring once per refresh, cv2 blends instead of fancy indexing,
  wedge sectors cached per frame): four panels 160 ms -> 59 ms. With 4 viewers: ~4-6 fps, frame age ~200-220 ms (target < 150 ms is still NOT met).
- Wedge drawing now defaults to 'ground' style: the radial edges and the range arc lie ON THE FLOOR (each edge emerges from its vanishing point on the horizon / eye-level line
  and runs toward the camera; bright = inside the range limit, dim = beyond it); horizon line and camera-centre cross drawn. 'planes' (full-height vertical planes) kept as a toggle.
  For an upright camera at 1.3 m the floor closer than ~2.4 m is below the frame, so the in-range part is off-image: tilt the camera down ~20 deg to see the whole wedge.
- Obstacle region shape selectable: 'corridor' (default; constant half-width 0.6 m, forward limit 2.0 m; drawn as RAILWAY LINES on the floor converging to the horizon vanishing point,
  sleepers every metre, gold limit line) or 'wedge' (angular). Pipeline, sounds, steering, radar and zone bars all follow the selected shape; flank = 0.9 m beside the corridor, silent context only.
  Controls: dashboard shape button + width/range sliders, GET /wedge?shape=corridor|wedge&width=M&half=DEG&range=M.
- Obstacle range limit set to 1.0 m (was 2.0 m): only things inside the corridor AND within 1 m count. Urgency curves now scale with the range (full urgency at <= 0.6 m, alarm at <= 0.9 m).
  Known consequence: at 1 m/s the first instruction comes at ~0.8 m (3-frame confirmation) = under 1 s of warning, before ~200 ms frame age + Bluetooth latency.

## Walk recorder + replay scoring
- `nav/recorder.py`, page `/record` (linked from the dashboard): Start / Pause / Resume / Stop, a scenario type, and one-tap ground-truth marks (obstacle ahead/left/right, passing beside, clear path, note).
- Saves raw stereo pairs (JPEG q95, ~45 KB each, ~1.6 GB/hour) + `decisions.jsonl` (raw cues, audio, speech, zones, timings) + `meta.json` under `captures/walks/<time>_<name>/`. Not pushed (captures/ is ignored).
- The pipeline only does a non-blocking queue put; encoding/disk run in a nice-19 thread. Measured: depth 101 ms, latency 178 ms, 5.3 fps with and without recording. If the writer falls behind, frames are dropped AND counted (shown on the page). Disk < 2 GB free or a writer error stops the recording and shows the error.
- `tools/replay.py <walk> [--rerun]`: lists every audible event (with snapshot), and scores marked segments (clear = silent, ahead = warn, left/right/beside = mild nudge, no stop/alarm). `--rerun` pushes the saved frames through the CURRENT code (~0.6 s/frame) so a fix can be tested on the same walk before deploying.
- Caveat: the camera auto-levels only when it sees floor for ~7 s; until then only things < 1.2 m count.

## Annotation by review instead of live taps; "not levelled" guard no longer hides people
- /record: the mark buttons are gone; pick the walk type only. The endpoint `/rec/mark` still exists.
- `tools/annotate.py <walk>`: re-runs the walk and writes review sheets (3x3 tiles ~1 s apart: image + depth tint, frame/time, live decision, nearest ahead distance, sideways image motion) so a walk can be annotated by viewing it. Annotations go to `<walk>/annotations.json` (`{"segments":[{"label","f0","f1"}]}`), which `tools/replay.py` scores against (clear / ahead / left / right / beside).
- FOUND on the first test clip: two people 0.55-0.75 m in front filled the view, the pipeline detected the obstacle (0.74 m), then the not-levelled guard (">25% of the image is one obstacle -> assume wrong-tilt floor/ceiling") SILENCED it. Real miss, caused by my earlier false-alarm fix.
- Fix: `plane_like()` / `unlevelled_filter()` in hazards.py. Only hold back when the candidate region is a floor/ceiling-type plane (inverse depth linear in image row: r2 > 0.7 and relative change > 0.4). Synthetic floors/ceilings at 15-60 deg: r2 1.00, rel >= 0.48 (held back). Real person/wall frames: r2 0.03-0.12 (kept, warns). One implementation shared by app.py and replay.py.
- NOT validated: a real ceiling/floor recording (only synthetic planes). Real texture noise will lower r2 for planes, still far above the 0.12 seen on people.

- /record now shows the live camera (left) and the vest overlay from page load, before and during recording (reconnects itself after a service restart). Streams are drawn only while a page is open, at ~2.5-3 fps.

## Cameras remounted upright (no 180 deg flip) + calibration capture page
- Cameras: flip removed (`CAM_FLIP=1` restores the old upside-down mount) and the roles swapped (left=cam0, right=cam1; env CAM_LEFT/CAM_RIGHT): verified from a live pair (a person is further right in the left image).
- The OLD stereo calibration is INVALID for the new mounting (cameras now differ visibly in pointing). Old pairs: captures/calib_old_rig/, old result: calibration/stereo_calib_old_rig.npz.bak. Until recalibrated, depth/obstacle output must not be trusted.
- New page /calibrate: live raw left|right views with the board detected, Capture (full-res 1640x1232, saved only if the 9x6 board is found in BOTH), Undo, 3x3 coverage map and hints. Solve with `python3 calibration/calibrate.py --drop-worst 3`, then restart nav.

- UPDATE: the cameras were put back in the original mounting. Tested all 4 flip/order combinations against the saved calibration: flip ON + left=cam1/right=cam0 (the original) gives 0.0 px median row error, 100% positive disparity, 79% valid depth; the "upright" settings are worse (2.0 px / 91%, or broken). Defaults restored (CAM_FLIP=1, left=1, right=0); old calibration is valid again and its 34 pairs are back in captures/calib/. /calibrate page stays available.

- /record: saved walks have a Play button: plays the left camera frames at the recorded timing (0.5x-4x), scrub bar, and for every frame the vest headline (green clear / amber sounds / red alarm), which sounds/speech it made and the distance ahead. Endpoints /rec/walk and /rec/frame validate the folder name (no path traversal; tested).

- /record: each saved walk has a Delete button (browser confirmation, then the server also needs confirm=yes). Refuses names with anything but letters/digits/_/-, symlinks, folders outside captures/walks, and the walk currently being recorded. Logic tested on a throwaway temp folder only; the live button has not been exercised.

## First 8 recorded walks: inference, diagnosis, fixes (before -> after, frame-level vs inferred reference)
Walks: 1 clear_indoor (43 s), 4 obstacle_ahead, 3 pass_beside (all dim office, camera not levelled, walker ~0.4 m/s). Labels: `tools/autolabel.py` (non-causal 5-frame median depth, solid mass >=1200 px and >=40x40 px inside the 0.45-1.0 m corridor) + eyeballed against review sheets. Score: `tools/evalall.sh` (false-alarm frames = sound with no reference obstacle within +-3 frames; misses likewise).
- BEFORE (as it ran live): clear walk 47% false-alarm frames; obstacle walks 5/27/22/84%; pass-beside 47/37/56%; 0 of 86 obstacle frames missed. Recall was fine, precision was not.
- Causes found from the frames: (1) 22% of all "obstacle" distances were exactly the stereo search limit (~0.40 m) = failed matches; (2) thin speckled strips on object edges (e.g. top edge of a whiteboard read 0.72 m while the board was 2 m away) passed a 600 px blob test; real obstacles inside 1 m are big masses (largest counted blob: obstacle frames p10 5300 px, clear frames p95 1900 px).
- FIX 1 `nav/depth.py`: disparity within 3 of the search limit is invalid.
- FIX 2 `nav/hazards.py` `_solid()`: a cue needs one connected solid mass of >= 2500 px (<= 1.15 m; scaled 1/d^2 beyond, floor 600 px).
- AFTER: clear walk 4% false-alarm frames (the 4 remaining events: 2 real near objects at 0.8-0.9 m that the labeller missed, 1 blurred frame, 1 trailing "Walk straight"); obstacle walks 0/0/0/10%; pass-beside 5/1/2%; still 0 of 86 obstacle frames missed. Timing unchanged (zones 28 ms, policy 12-15 ms).
- Tried and REVERTED: resetting the confirmation count when a cue's distance jumps > 0.35 m (no effect on these walks).
- CAVEATS: thresholds were chosen on these same 8 walks, in one room at night, so the numbers are optimistic; labels are inferred from the same depth sensor (partly circular). Needs new, different walks to confirm. `tools/replay.py` caches depth in `<walk>/depth_cache.npz` (atomic write: two power cuts happened while running this).

## Hailo model-zoo evaluation (Hailo-8, no pipeline change)
Tested on-device (nav stopped briefly, restarted) on 24 frames from 4 recorded walks, HEFs from the public zoo (not installed; kept in job tmp).
- stereonet (368x1232, 2 inputs, 6 contexts): 196 ms/frame in-process, `hailortcli benchmark` 5 fps (zoo claims 10.8); near objects (chair ~0.5 m) read far -> rejected.
- scdepthv3 5 ms, fast_depth 3 ms, depth_anything_v2_vits 34 ms: relative (not metric) depth, no scale; plausible structure, usable only as a hint. Not adopted.
- yolov8s (current) 12 ms; yolov11s 22 ms; yolov8m 36 ms: no clear gain on these frames, and detections do not drive hazards. Kept yolov8s.

## Hybrid depth experiment: stereo (CPU) + Depth Anything V2 small (Hailo NPU) — OFFLINE ONLY, not wired into the live service
- Added `nav/reldepth.py` (NPU net, `models/depth_anything_v2_vits.hef`, 34 ms), `StereoDepth.fuse()` (monotone-curve fit of the net's relative depth to the stereo disparity, drop stereo pixels that disagree with the surface unless they form a big coherent mass, fill holes next to supported pixels), `tools/relcache.py`, `tools/jitter.py`, `FUSE=<tag>` in `tools/replay.py`.
- Result on the 8 walks (frame level): missed obstacle frames 0/86 (same as before; an early version with a straight-line fit missed 10/19 on one walk because the net is not linear close up -> fixed with the curve + keeping big disagreeing masses). False-alarm frames 14 (stereo only) vs ~24 fused: NOT better. Depth maps look visibly cleaner (holes filled, solid silhouettes) but the frame-to-frame change metric is unchanged. Fusion CPU cost 176 ms -> 38 ms after sub-sampling the fit.
- Live pipeline unchanged (fuse() runs only when a relative map is passed).

## Depth mode switch + stereo tuning + segmentation survey
- Live switch "Depth: raw stereo / FUSION" (dashboard header, `/depthmode?m=raw|fusion`, env `DEPTH_MODE`). Default raw. YOLOv8s + Depth Anything V2 share the Hailo-8 through one scheduled VDevice (both: 60 ms vs 12 ms YOLO alone). Fusion is applied between frames; any fusion error or weak fit (inlier < 0.5) falls back to plain stereo and is reported (`fusion_error` in /status, button turns red). Cost in fusion mode live: depth ~100 -> ~150 ms, 5.5 -> 4.1 fps, latency 168 -> ~240 ms.
- Stereo tuning on the 8 walks (false-alarm frames / missed): block 5 no blur (current) 14/0; block 7 22/0; gaussian blur 5 20/0. Current settings kept.
- Semantic segmentation in the Hailo-8 public zoo is Cityscapes (street scenes) or Pascal VOC only. Tried segformer_b0_bn (135 ms) and ddrnet_23_slim (53 ms) on our frames: the office comes out as building/car/train/road, chairs not found -> unusable indoors. No ADE20K/NYU model is published for Hailo-8.

## Still-camera jitter investigation (CORRECTED)
- Earlier note claimed the first clip drifted ~5 deg and that the neural depth was noisier than stereo. WRONG: cv2.phaseCorrelate reports a constant ~0.5 px shift even for identical images, so the "pan" was an artifact and the registration step distorted those numbers. tools/stillbench.py now subtracts that bias.
- Clean clip `still_chair` (camera still, chair ~1.0 m ahead, L/R brightness ratio 1.00-1.01): raw SGBM disparity std 0.23 px, current temporal filter 0.16 px, neural net alone with one fixed scale 0.20 px, fusion + filter 0.16 px (no gain). Valid pixels ~45-50%, validity flips ~2.3% of pixels per frame with the filter (6% raw), 3.8% of pixels >1 px std with the filter (1.8% raw).
- What the walker sees on that clip: nearest distance ahead 0.99 m, std 1.1 cm, no cue switching, no sound. Pixel-level depth noise is already small when still; the remaining visible jitter is holes switching on/off and occasional jumps.
- The two cameras do auto-expose independently (first clip: L/R brightness differ 6-20%, jumps at different moments); not an issue in the clean clip.
- Local L/R brightness equalisation (`STEREO_PHOTO=local`): cut false alarms 14 -> 6 on the walks but missed obstacles on 2 walks (15/19, 8/8): rejected for live use, env switch only (default none).
- Open: stationary-aware temporal filter (hold valid pixels longer when nothing moves; accept nearer readings at once) to remove hole flicker; exposure sync only if a clip with a real L/R mismatch shows a benefit.

## Dashboard: raw / neural panels
- Two extra panels, `/stream/raw` (stereo before fusion) and `/stream/neural` (the net's relative depth, per-frame display scaling), next to the main depth map (what the vest uses: raw stereo, or the fused map when Depth = FUSION). Both show a note in raw mode. References only, no extra copies on the decision path.

## Dashboard buttons frozen (fixed)
- Cause (inferred, not reproduced in a real browser): the two extra panels made six live MJPEG streams on one page; browsers allow only 6 connections per host, so button clicks and the /status poll queued forever. Fix: dashboard panels now poll single JPEG snapshots (`/snap/<name>`, ~3 fps, no held connection); the renderer draws a panel only while it is being polled. `/stream/<name>` still exists (the recorder page uses two).

## Beeps-only, spatial output
- Hazard output is now beeps only: `SPEECH_LEVEL` default 0, so no "Move left/right", "Approaching…", "Stop…" or "Walk straight" phrases (spoken words remain for system messages: start-up, vision lost, depth unreliable, heat/low power). Silent when the path is clear (unchanged).
- Beeps are rendered binaurally at the object's bearing (continuous, ITD + ILD + head shadow, 5 deg steps) instead of three fixed positions; the bearing is smoothed and scaled x2.5 (camera sees ~+-35 deg) to fill the left-right field. Verified numerically (level difference monotonic with bearing, 0 dB straight ahead, up to ~12 dB at the edges); NOT verified by ear.

## 3-D sound and speed
- Sound: cues carry an elevation (above/below the camera). Plain beep when level; above = higher pitch, rising glide, bright air layer; below = lower pitch, falling glide, dull layer; azimuth panning unchanged (straight ahead = both earbuds). `/test?...&el=40` to audition. Synthetic cues, not a measured HRTF; not validated by ear.
- Speed: stereo matched at half resolution by default (`STEREO_SCALE=0.5`, 1.0 restores the old path), temporal filter on the small grid, lens check subsampled (was 36 ms). Live 5 fps -> 12-14 fps, latency ~190 -> 70-130 ms. 8-walk replay: 0 missed obstacle frames (as before), false-alarm frames 14 -> 27. A threaded stage-A/stage-B pipeline was tried and was slower (GIL/CPU contention): reverted. `tools/profile_pipeline.py` added.

## Left / right / centre sound redesign + recording scenarios
- Record page scenarios added: left_obstacles, right_obstacles, center_obstacles (to be recorded and analysed).
- Obstacle beeps: left = left earbud only, right = right earbud only, centre = both. Pitch 500->1500 Hz as the obstacle goes 1.2->0.4 m, loudness ~ 1/distance. Elevation no longer shifts pitch (timbre only). Verified numerically (channels, rms, peak frequency); not by ear.

## Left-obstacle recordings analysed
- Relabelled walk_ground and walk31_outside as left_obstacles; walk_3 only its first 50 s (frames 1-425, `analysis_window.json`) is used.
- Finding: obstacles were ahead-zone cues at bearings -23..+29 deg (no flank cues). The sound centre band was 18.6 deg, so 72% of sounds played in BOTH ears. Now +-8 deg with 2.5 deg hysteresis (left 46 / both 29 / right 25 %; the right share is real objects on the right, e.g. a standee at +22 deg in walk_3). Distances of played cues 0.43-0.99 m, covered by the 1.2->0.4 m pitch/loudness code. Not verified by ear.

## Learning from all left_obstacles walks (12 walks; walk_3 first 50 s only)
1208 lane-ahead obstacle cues: bearing 5/25/50/75/95 % = -21/-16/-8/+5/+23 deg; left (<-8) 49 %, centre 29 %, right 22 %; distance 5/50/95 % = 0.49/0.69/0.92 m. Walks differ a lot (median bearing -17..+1 deg): outdoor pillar walks are clearly left, bench/board walks are mostly centre/right. Kept the 8 deg centre band (no clean split in the data); pitch/loudness distance range changed 1.2->0.4 m to 1.0->0.4 m to match the observed distances.

## False-positive reduction + side objects
- Phantoms (window glare, far walls) were small cluster masses; real obstacles large. SOLID_PX 2500 -> 5000 (largest value with 0 misses on the 8 labelled walks; false-alarm frames 27 -> 13). Next-nearest solid cluster is tried (CLUSTER_TRIES=3). Side objects within 1.0 m now sound in their own earbud (SIDE_RANGE_M). On the 22 left/right recordings sound frames fell 35-38 % -> 24-25 % and side agreement rose ~60 % -> 75 %. Not all false positives are removed (9 frames remain on the clear walk 184429; blur and window edges still trigger occasionally); not verified by ear.

## Review page (/review)
Web page listing false positives / false negatives / true positives of all recorded walks with overlay thumbnails, raw left/right frames, and human marks that override the automatic reference. `tools/build_review.py` builds it (captures/review/, not in git). The automatic reference for the non-annotated walks is a proxy.

## Blur gate, reference v2 grouping, offline compute box
- nav/quality.py BlurGate: no hazard cues on motion-blurred frames (sharpness < 15 and < 0.85x recent median). 0 missed obstacle frames on the 8 labelled walks; removes ~10 % of sound frames on the left/right walks.
- Review reference: group fragments, motion-tolerant persistence, spatial TP rule; 6 reported "TP labelled FP" frames now TP.
- Offline processing/evaluation moves to the 20-core machine (code + recordings synced to ~/openvest_offline; depth matches the Pi to 0.7 mm; 11 ms/frame). The Pi only deploys.
- Smear hold-back (nav/quality.py `BlurGate.hold`, offline replay only, NOT wired into the live app): during a turn-smear, new cues wait up to 2 frames. Measured on 22 left/right walks (420 smeared frames): sound on smeared frames 131 -> 121 (hold 2), 112 (hold 3, one obstacle frame missed on 185536_walk), 93 (hold 6, that obstacle fully missed). Gain is small because most sound on smeared frames is cues already established before the turn.

## Neural check for fusion mode (nav/neuralgate.py)
- Rule: in fusion mode a stereo obstacle sounds only if at least 1,000 of its pixels lie inside the nearest 25% of the neural depth map. Floor/step cues are never checked. Any error inside the check lets the cue through. Switch off with NEURAL_GATE=0. Plain stereo mode is unchanged.
- First version (30% of the object inside the nearest 25%) was wrong: a big object such as a whiteboard fills the picture, so the nearest 25% is only a slice of it. It silenced real obstacles (15/15 on one labelled walk). An absolute pixel count fixes that.
- Measured offline (neural maps cached by tools/neural_cache.py, raw stereo cues): the 8 hand-labelled walks give the same result as plain stereo (3/550 false-alarm frames, same 8/81 missed, which come from the blur gate); the 30 hand-judged frames go from 16 right to 22. Those 30 frames were also used to choose the setting, so 22 is optimistic.
- Tried and rejected: excluding the bottom (floor) rows from the nearest 25%, and requiring the neural map to agree with stereo distance per object. Both made the vest miss many more real obstacles on the labelled walks (24-37 of 81).
- Still wrong after the check: 135830_walk-9 #367/#371/#437 (stereo and neural both say a roof edge / branches at the far left are 0.6 m away) and 124638_walk #47 (real obstacle, silenced).
- Not verified: by ear; on a live walk; fusion mode with the check on the labelled walks (offline tests use raw stereo cues, live fusion uses cleaned depth). Fusion mode runs at about 4.5 fps.
- Tools: tools/gate_eval.py (hand-judged frames), tools/ng_stats.py, tools/neural_cache.py, tools/review_server.py (review page only, while the Hailo is busy).
- Correction to the blur note above: the directional blur rule IS wired live (one shared rule for live and review).

## 2026-12-16
- New: outdoor walk depth videos (RAFT-Stereo vs Fast-FoundationStereo, both raw, PC) at /comparison/video_comparison.html, linked from /comparison. Tools: tools/newmodels/walk_depth.py, walk_video.py, walk_stats.py, tools/publish_videos.py, tools/make_video_page.py. See docs/PIPELINE.md section 24.
- nav/app.py: /comparison/*.mp4 now served with Range support (206 partial content); nav/review.py knows .mp4. Needed a nav restart.
- Fast-FoundationStereo on the Hailo: port started and stopped after the chip-speed test (about 1 fps or less); see section 23.
- Blur test (offline only, not in the live vest): hold the last sharp depth map for up to 3 blurred frames, shown with RAFT and Fast-FoundationStereo on 2 walks at /comparison/video_comparison.html. New: tools/blur_runs.py, tools/newmodels/blur_hold_video.py, walk_depth.py start-frame argument. See docs/PIPELINE.md section 25.
- Exposure cap (blur fix, off by default): main-page button / `/expocap?level=0|1|2` limits the camera shutter to 16 or 8 ms (gain rises instead). Recordings now log exposure time, gain and cap per frame (`decisions.jsonl`); `tools/expo_stats.py` compares walks. nav/app.py, nav/dashboard.py; see section 26.
- Docs catch-up (2026-12-16): PIPELINE.md sections 27-33 and a rewritten, comprehensive PROJECT_REPORT.md cover the work that had not been written down yet: sideways-shift fix and smoothing switches (`nav/depthfix.py`, `/stereofix`, `/smooth`), the `/raft` live button, full-size matching `STEREO_SCALE=1.0`, left/right time gap (`pair_gap_ms`, `tools/sync_check.py`), the /comparison page family (8MP, FastSAM, indoor, corridor, newer networks), the matcher/segmentation survey, the review pages, the newest walks with exposure cap, and the Hailo-10H note.
- New walks (exposure cap 16 ms): three left_obstacles walks and two outside walks; RAFT-Stereo and Fast-FoundationStereo depth videos for them on /comparison/video_comparison.html (walk-outside uses the first 90 s only).
- /review rebuilt (2026-12-16): only the five exposure-capped walks; RAFT-Stereo is the prediction (the vest logic run on RAFT depth, every 2nd frame) and its sounds are taken as ground-truth positive (start as TP); you mark each frame Prediction right / wrong (positive+wrong = FP, silent+wrong = FN). Old review data is in `captures/review_old_20261216/`. Builder: `tools/build_review_raft.py` (20-core PC). RAFT depth is raw (no temporal filter; the filter made it patchy). Counts only, not accuracy.
