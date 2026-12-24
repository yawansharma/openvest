"""Staircase detection (the LIVE detector, nav/stairs.py) over walks WITHOUT hand labels, plus page sections.
Per walk: captures/stairs_depth/live_<walk>.json (per-frame p / on / dir / alert), comparison/stairs_live_<id>.png (timeline) and .mp4 (picture + probability bar + alerts).
No ground truth is used or claimed: the only check is whether the announced direction matches the recording type (stairs_up / stairs_down).
usage: today_section.py run <walk>...   (needs captures/stairs_depth/<walk>_hailo.npz and captures/stairs_trim/<walk>)"""
import os, sys, json, subprocess, numpy as np, cv2
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path.insert(0, ROOT); os.chdir(ROOT)
C = "captures/comparison"; D = "captures/stairs_depth"; T = "captures/stairs_trim"
EXTRA = ["20261220_141833_walk-2", "20261220_141941_walk-1", "20261220_142756_walk-3", "20261220_143209_walk-4", "20261220_143432_walk-5"]
GREEN, AMBER, RED, GREY = (80, 200, 80), (40, 160, 245), (70, 70, 230), (60, 60, 60)
meta = lambda w: json.load(open(f"{T}/{w}/meta.json")); want = lambda w: "up" if meta(w)["scenario"] == "stairs_up" else "down"


def run_walk(w, sd, det):
    z = np.load(f"{D}/{w}_hailo.npz"); m = meta(w); n = len(z["ids"]); dt = m["active_s"] / max(1, n - 1); det.reset(); res = []
    for k in range(n):
        i = k + 1; l, _ = sd.rectify(cv2.imread(f"{T}/{w}/left/{i:06d}.jpg"), cv2.imread(f"{T}/{w}/right/{i:06d}.jpg"))
        d = z["disp"][k].astype(np.float32); disp = np.where((d > 1.0) & (d < sd.max_disp - 3.0), d, np.nan); depth = np.full((492, 656), np.nan, np.float32)
        with np.errstate(divide="ignore", invalid="ignore"): depth[sd.y0:sd.y1] = sd.f * sd.B / disp[sd.y0:sd.y1]
        r = det.update(l, depth, now=1000.0 + k * dt); r["i"] = i; r["t"] = round(k * dt, 1); res.append(r)
    json.dump(res, open(f"{D}/live_{w}.json", "w")); return res


def timeline(w, res, path):
    n = len(res); cw = max(5, 900 // n); W = cw * n + 110; img = np.full((92, W, 3), 24, np.uint8)
    for r, nm in ((0, "probability"), (1, "detector")): cv2.putText(img, nm, (4, 30 + 34 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    for k, r in enumerate(res):
        x = 100 + k * cw; h = int(round(28 * r["p"])); img[6 + 28 - h:6 + 28, x:x + cw - 1] = GREEN if r["p"] > .5 else (110, 110, 110)
        img[40:68, x:x + cw] = (AMBER if r["dir"] == "up" else RED if r["dir"] == "down" else GREY) if r["on"] else GREY
        if r["alert"]: cv2.rectangle(img, (x, 70), (x + cw - 1, 84), (255, 255, 255), -1)
    cv2.putText(img, "white = spoken alert   amber = UP   red = DOWN", (100, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 170, 170), 1, cv2.LINE_AA); cv2.imwrite(path, img)


def video(w, res, path):
    m = meta(w); fps = max(1.0, round(len(res) / max(m["active_s"], 1e-3), 2)); Hb = 78
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"656x{492 + Hb}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    shown = 0; txt = ""
    for k, r in enumerate(res):
        im = cv2.imread(f"{T}/{w}/left/{r['i']:06d}.jpg"); bar = np.zeros((Hb, 656, 3), np.uint8)
        if r["alert"]: shown = 4; txt = r["alert"]
        label = f"STAIRS {r['dir'].upper() if r['dir'] else '?'} AHEAD" if r["on"] else "no staircase"; col = (AMBER if r["dir"] == "up" else RED) if r["on"] else (170, 170, 170)
        cv2.putText(bar, f"{label}   p={r['p']:.2f}  P(up)={r['p_up']:.2f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 1, cv2.LINE_AA)
        cv2.rectangle(bar, (10, 36), (10 + int(300 * r["p"]), 46), GREEN if r["p"] > .5 else (110, 110, 110), -1); cv2.rectangle(bar, (10, 36), (310, 46), (120, 120, 120), 1)
        if shown > 0: cv2.putText(bar, f'SPOKEN: "{txt}"', (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA); shown -= 1
        cv2.putText(im, f"{w[9:]}  frame {r['i']}  {r['t']:.0f} s  [{meta(w)['scenario']}]", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA); ff.stdin.write(np.vstack([im, bar]).tobytes())
    ff.stdin.close(); ff.wait()


def summary(w, res):
    on = [r for r in res if r["on"]]; al = [(r["i"], r["alert"].replace("Stairs ", "").replace(" ahead", "")) for r in res if r["alert"]]; wd = want(w)
    return dict(n=len(res), on_frac=len(on) / len(res), agree=(sum(r["dir"] == wd for r in on) / len(on)) if on else None, alerts=al, first=(al[0][0] if al else None), want=wd)


def live_html(walks=EXTRA, heading="Staircase detection on the rest of today's recordings"):
    rows = tab = ""
    for w in walks:
        if not os.path.exists(f"{D}/live_{w}.json"): continue
        res = json.load(open(f"{D}/live_{w}.json")); s = summary(w, res); sid = w[9:]; m = meta(w); ag = "no frames flagged" if s["agree"] is None else f'{s["agree"]:.0%}'
        tab += f'<tr><td>{sid}</td><td>{m["scenario"]}</td><td>{s["n"]} / {m["active_s"]:.0f} s</td><td>{s["on_frac"]:.0%}</td><td>{ag}</td><td>{len(s["alerts"])}</td></tr>'
        al = ", ".join(f'frame {i}: {t}' for i, t in s["alerts"]) or "none"
        rows += f'<div class=v><h3>{sid} &middot; <b>{m["scenario"]}</b> <span>{s["n"]} frames, {m["active_s"]:.0f} s &middot; flagged as staircase {s["on_frac"]:.0%} of the time &middot; announced direction matches the recording type on {ag} of flagged frames &middot; spoken alerts: {al}</span></h3><img src="/comparison/stairs_live_{sid}.png"><video controls preload=metadata src="/comparison/stairs_live_{sid}.mp4"></video></div>'
    if not rows: return ""
    return f"""<h2>{heading}</h2><div class=note>The <b>live detector</b> (the same code that now runs in the vest app, <code>nav/stairs.py</code>, trained on the 11 earlier walks) replayed frame by frame at the real recording rate over walks it has never seen. <b>There are no hand labels for these frames</b>, so there is no accuracy figure: the table only shows how often it says "staircase", how many alerts it would have spoken, and whether the direction it announced matches how the walk was recorded. Depth: RAFT-Stereo on the Hailo-8.</div>
<table><tr><th>walk</th><th>recorded as</th><th>frames / time</th><th>flagged staircase</th><th>direction matches recording</th><th>spoken alerts</th></tr>{tab}</table>{rows}"""


if __name__ == "__main__" and sys.argv[1] == "run":
    from nav.depth import StereoDepth
    from nav.stairs import StairDetector
    sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); det = StairDetector(sd)
    for w in sys.argv[2:]:
        res = run_walk(w, sd, det); sid = w[9:]; timeline(w, res, f"{C}/stairs_live_{sid}.png"); video(w, res, f"{C}/stairs_live_{sid}.mp4"); s = summary(w, res)
        print(f"{sid:22s} {meta(w)['scenario']:11s} n={s['n']:3d} flagged {s['on_frac']:.0%}  direction agrees {s['agree'] if s['agree'] is None else round(s['agree'], 2)}  alerts {s['alerts']}", flush=True)
