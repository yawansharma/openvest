# Evaluation: what we know, and what we do not

> **Read this first.** There is **no trustworthy ground truth** for these walks. Nobody has labelled every frame, and the labels that exist are coarse and known to be inaccurate. Almost every number in this project compares a method with another method or with a reference built from the vest's own stereo. **Read every number as a count or as "how two methods differ", never as accuracy.** The only experiment that would give real accuracy is a tape-measure test (below).

## The data

37 walks were recorded with the vest. Five of them were recorded with an **exposure cap** (the shutter never open longer than 16 ms, so the picture is less smeared when walking). Those five are the ones used for the depth-model comparisons and the review page:

| Walk | Where | Frames |
|---|---|---|
| `walk-1-left` | dark indoor corridor, obstacles on the left | 382 |
| `walk-2-left` | glass doors | 356 |
| `walk-3-left` | garden stone path, outdoors | 282 |
| `walk-outside` | outdoors (first 90 s) | 419 |
| `walk-2-outside` | outdoors, covered walkway | 414 |

Recordings are not in the repository (they contain people and places). Each recorded frame stores both camera images, the decision, the cues, and exposure and gain.

## Depth models compared

| Model | Where it runs | Notes |
|---|---|---|
| SGBM stereo (OpenCV) | **the live vest** | Fast, leaves 25–50 % of near pixels empty. |
| RAFT-Stereo | offline PC, about 2–3 s per frame | Dense, smooth, always returns a depth. Used for the review page. |
| Fast-FoundationStereo | offline PC, about 2.4 s per frame | Smoother still; run on every second frame, the other frames repeat the previous depth. |
| Depth Anything V2 (small) | Hailo-8 | Single-camera, relative depth only. Used as a second opinion ("fusion"): a beep needs the stereo model *and* this one to call the thing near (nearest 35 % of the picture). |

How often each variant makes the vest beep on the five walks (counts of frames):

<img src="media/beep_share.png" alt="Share of frames with a beep" width="760">

| Walk (frames) | RAFT | FFS | RAFT + DAv2 | FFS + DAv2 |
|---|---|---|---|---|
| walk-1-left (382) | 163 | 183 | 160 | 172 |
| walk-2-left (356) | 169 | 188 | 165 | 182 |
| walk-3-left (282) | 160 | 178 | 150 | 168 |
| walk-outside (419) | 88 | 139 | 76 | 120 |
| walk-2-outside (414) | 117 | 157 | 101 | 145 |

Fast-FoundationStereo beeps more than RAFT-Stereo on all five walks, and adding Depth Anything V2 removes some beeps for both. **That does not say which one is right.** To know that you have to look at the frames.

## The review page (`/review`)

The page is how a person looks at the evidence.

- Every recorded frame is run through the vest's logic on RAFT depth. A frame where RAFT makes a sound is **taken as a positive** (shown as **TP**), as agreed, until a person says otherwise.
- The person opens a frame and marks it **Prediction right** or **Prediction wrong**.
  - Sounding and marked wrong → **FP** (false alarm).
  - Silent and marked wrong → **FN** (missed obstacle).
  - Silent and not marked → not shown.
- Each card shows the camera image with the pixels that caused the sound in red, and the depth maps from SGBM and RAFT next to it.
- Marks are stored in `captures/review/gt.json`, keyed `<walk>:<frame>`.

Because RAFT defines the starting point, TP/FP/FN here are **about agreement with a person's marks**, not about the world.

## The left-edge blind strip

Debugging the frames a person marked "wrong" found a common cause: in every one the beep came from a strip of picture at the **left edge**.

**Why.** Disparity for a point at depth `z` is `d = f · B / z`. A point at column `u` in the left image appears at column `u − d` in the right image. If `u < d`, the partner would be **outside the right picture**. There is nothing to match, and the network guesses. It guesses "very near" (0.5–0.6 m), which is right in the beep range.

**Fix** (`Geometry.project` in `nav/hazards.py`): pixels with `u < f·B/z + 4 px` are treated as no value. The four extra pixels are a safety margin.

<img src="media/edge_fix_before_after.jpg" alt="Before and after" width="900">

**Effect** (counts):

- Of 14 frames a person had marked wrong, 11 stopped beeping.
- Over the five walks, beeping frames went from 178 → 163 (walk-1-left), 179 → 169, 160 → 160, 125 → 88, 145 → 117. In total 111 beeping frames went silent and 21 started (the ones sampled were door frames and railings; a likely reason is that the edge strip no longer wins the choice of nearest object, which was not verified).
- **Not fixed (4 of 15 checked):** two frames where both depth models agree an object is about 0.35 m away (needs a person to say why they marked it wrong), one frame that still beeps at 0.8 m, and one where RAFT says 0.57 m but FFS says about 3 m. These are open.

**Side effect to be aware of.** A real, very close obstacle at the very left edge of the picture may now be silent until it moves further into view. The lane is 1.2 m wide and centred, so this should matter little, but it has not been tested in the field.

## How a trustworthy evaluation would look

1. Place obstacles at tape-measured distances (0.5, 1, 2, 3 m), at several positions across the lane and heights, in the lighting you care about (dim corridor, bright sun, shade).
2. Record with the vest.
3. Compare each method's distance at those pixels and whether it beeps, against the tape.
4. Repeat the same route with the exposure cap off and on, at least 4–8 pairs, to see whether the cap really reduces blur.
5. Have wearers judge the sounds by ear. No result so far is about the sounds, only about the decisions.

If you can help with this, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## Other results in this repository

Earlier experiments (matcher survey, FastSAM segments, RAFT and Fast-FoundationStereo on the Hailo-8, blur holding, sideways-shift fix) are written up with their caveats in [PIPELINE.md §22–§32](PIPELINE.md#22-raft-stereo-on-the-hailo-8-experiment-not-in-the-live-service) and [PROJECT_REPORT.md](PROJECT_REPORT.md).
