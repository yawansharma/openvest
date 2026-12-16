"""Fusion-mode false-alarm check: a stereo obstacle may sound only if the neural depth net agrees it is among the nearest things in view.

The net's map is relative (no metres), so 'near' means 'inside the nearest PCT-percentile slice of the picture' (default: nearest 25%).
A stereo obstacle passes when at least MIN_PX of its pixels lie inside that slice.  Measured offline on the recordings
(see CHANGELOG): same obstacles kept as plain stereo on the 8 hand-labelled walks, more hand-judged false alarms silenced.
Floor/step cues carry no pixel mask and are never gated.  Any error here lets the cue through (the check must never be the reason a hazard goes silent)."""
import numpy as np, cv2, os
PCT = float(os.environ.get("NEURAL_PCT", 75)); MIN_PX = float(os.environ.get("NEURAL_PX", 1000)); TOP = 0.12      # ignore the top rows the stereo never uses

def near_mask(rel, size=(656, 492), pct=None):
    big = cv2.resize(rel.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    return big >= np.percentile(big[int(TOP * size[1]):], PCT if pct is None else pct)

def gate(raw, dbg, rel, size=(656, 492)):
    """raw: cue list from analyse_cues() + floor cues; dbg: [(zone, mask)] from analyse_cues(..., dbg), one per leading cue.  Returns (kept cues, number removed)."""
    try:
        near = near_mask(rel, size); keep = []; cut = 0
        for n, c in enumerate(raw):
            if n < len(dbg):
                mk = dbg[n][1]
                if mk is not None and mk.any() and float((mk & near).sum()) < MIN_PX: cut += 1; continue
            keep.append(c)
        return keep, cut
    except Exception:
        return raw, 0
