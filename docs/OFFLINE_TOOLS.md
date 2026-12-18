# The offline lab

The Pi is too small to run the best depth networks in real time. The offline lab re-runs **recorded walks** on a bigger computer using the vest's own decision code and audio engine, so you can see and hear what the vest *would* do with a different depth source.

We used a 20-core PC with no GPU (RAFT-Stereo takes about 2–3 s per frame there). Any machine with enough cores and Python works.

> Recordings, depth caches and model weights are **not** in the repository. You make them yourself.

## Workflow

```mermaid
flowchart LR
    REC[Record walks on the vest<br/>/record] --> COPY[Copy captures/walks to the PC]
    COPY --> DEPTH[Run a depth model on the frames<br/>tools/newmodels/walk_depth.py]
    DEPTH --> NPZ[(walk_raft.npz / walk_ffs.npz)]
    NPZ --> REPLAY[Replay through the vest logic<br/>tools/replay.py]
    REPLAY --> VID[Walk videos with sound<br/>tools/make_walk_videos.py]
    REPLAY --> REV[Review page cards<br/>tools/build_review_raft.py]
    REV --> PI[Copy to the Pi: /review]
    VID --> PI2[tools/publish_walk_guidance.py: /comparison/walk_guidance.html]
```

## 1. Record

Open `/record` on the vest, pick a scenario tag, press Start, walk, press Stop. A walk is a folder under `captures/walks/` with both camera images per frame and `decisions.jsonl`.

## 2. Depth from a model

`tools/newmodels/walk_depth.py` runs a model on the walk's frame pairs and writes `<walk>_raft.npz` (disparity per frame, with the focal length and baseline used). The loaders check that the focal length and baseline match the calibration in use.

Notes:
- RAFT-Stereo was run on *every* frame, odd and even (two passes). Fast-FoundationStereo was run on every second frame only; a frame without its own depth repeats the previous one.
- Model code and weights are not included. Follow each project's own instructions and respect its license.

## 3. Replay

`tools/replay.py` (`load`, `rerun`) runs recorded frames through the current cue finder, levelling, gate, arbiter and sound decisions. Useful environment variables:

| Variable | Meaning |
|---|---|
| `CACHE_TAG=raft` | use the RAFT depth cache instead of SGBM |
| `BLUR_GATE=0` | do not drop blurred frames |
| `NEURAL_GATE=1`, `NEURAL_PCT=65` | fusion: keep only obstacles in the nearest 35 % of Depth Anything V2's relative depth |

## 4. Walk videos with the vest's sound

```bash
python3 -I tools/make_walk_videos.py <walk>                                 # RAFT
MODEL=ffs python3 -I tools/make_walk_videos.py <walk>                       # Fast-FoundationStereo
MODEL=raft NEURAL_GATE=1 NEURAL_PCT=65 python3 -I tools/make_walk_videos.py <walk>   # + Depth Anything V2
```

Output: `walk_videos/<walk>_guidance.mp4` (+ `.json` with counts). The video shows the camera, the obstacle detection (red = makes a sound, yellow = seen, silent), the depth map, a timeline, and a LEFT / BOTH / RIGHT indicator. The audio is the vest's real audio engine, stepped offline on the recorded timestamps. Speech lines use pre-rendered `espeak-ng` files (`speech_wav/`, made on the Pi).

`tools/publish_walk_guidance.py` copies the videos to the vest so `/comparison/walk_guidance.html` can show them side by side. Edit the `R = ...` line at the top for your own PC login first.

## 5. Review page

```bash
python3 -I tools/build_review_raft.py <walk> [<walk> ...]    # one process per walk is fine
python3 -I tools/build_review_raft.py --merge                # combine into captures/review/index.json
```

Output: `captures/review/<walk>/<TP|FP|FN|TN>_<frame>.jpg` cards and `depth_tiles/<walk>/{sgbm,raft}_<frame>.jpg`. Copy `captures/review/` and `depth_tiles/` to the vest while **keeping `captures/review/gt.json`**, which holds a person's marks. The page reads that file each time.

Rebuild after changing any detection code; cards show what the *current* code does.

## Gotchas

- **Do not edit `nav/depth.py` lightly.** Its checksum is part of the depth-cache version, so a change makes every cache look stale.
- Use `python3 -I` on any script that reads untrusted data, so a stray file in the current directory is not imported.
- Never replace the vest's `captures/review/gt.json` with a build output; back it up first.
- Check nothing is recording (`curl localhost:8080/rec/status` shows `"state": "idle"`) before restarting the `nav` service.
