"""Frame-by-frame TP/FP/FN/TN of the LIVE staircase detector (nav/stairs.py) on all 8 stairs walks of 2026-12-20, against my by-eye hand labels.
truth: 1 staircase, 0 none, -1 unsure (excluded from counts, shown blue). prediction = detector 'on' (what the vest announces).
usage: frame_eval.py run   (replays the 3 walks that had no live json yet, scores all 8, writes comparison/stairs_frames.html + per-walk png/mp4/csv)"""
import os, sys, json, csv, subprocess, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import today_section as TS
from today_section import C, D, T, meta, want
WALKS = ["20261220_141430_walk-1", "20261220_141833_walk-2", "20261220_141941_walk-1", "20261220_142118_walk-2", "20261220_142756_walk-3", "20261220_143209_walk-4", "20261220_143432_walk-5", "20261220_145453_walk"]
COL = {"TP": (80, 200, 80), "FP": (60, 60, 230), "FN": (30, 140, 245), "TN": (70, 70, 70), "?": (200, 120, 60)}   # BGR
HEX = {"TP": "#50c850", "FP": "#e63c3c", "FN": "#f58c1e", "TN": "#464646", "?": "#3c78c8"}
L = json.load(open("captures/stairs_labels/hand_labels.json"))["walks"]


def outcome(t, on):
    return "?" if t < 0 else ("TP" if t and on else "FN" if t else "FP" if on else "TN")


def score(w, res):
    lab = L[w]; assert len(lab) == len(res), (w, len(lab), len(res)); rows = []
    for r, t in zip(res, lab): rows.append(dict(i=r["i"], t=r["t"], truth=t, on=bool(r["on"]), dir=r["dir"], p=r["p"], out=outcome(t, r["on"])))
    c = {k: sum(x["out"] == k for x in rows) for k in COL}; wd = want(w)
    tp = [x for x in rows if x["out"] == "TP"]; c["dir_ok"] = sum(x["dir"] == wd for x in tp); c["want"] = wd
    k = c["TP"] + c["FP"] + c["FN"] + c["TN"]; c["acc"] = (c["TP"] + c["TN"]) / k if k else None
    c["prec"] = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else None; c["rec"] = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else None; return rows, c


def strip(w, rows, path):
    n = len(rows); cw = max(5, 900 // n); img = np.full((128, cw * n + 110, 3), 24, np.uint8)
    for r, nm in enumerate(("truth", "detector", "result")): cv2.putText(img, nm, (4, 24 + 34 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    for k, x in enumerate(rows):
        X = 100 + k * cw; img[6:32, X:X + cw] = COL["?"] if x["truth"] < 0 else ((80, 200, 80) if x["truth"] else (70, 70, 70))
        img[40:66, X:X + cw] = ((40, 160, 245) if x["dir"] == "up" else (70, 70, 230) if x["dir"] == "down" else (110, 110, 110)) if x["on"] else (70, 70, 70)
        img[74:100, X:X + cw] = COL[x["out"]]
    cv2.putText(img, "truth: green=stairs grey=none blue=unsure | detector: amber=says UP red=says DOWN grey=says none", (100, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.putText(img, "result: green TP  red FP (false alarm)  orange FN (missed)  dark TN  blue unsure", (100, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (170, 170, 170), 1, cv2.LINE_AA); cv2.imwrite(path, img)


def video(w, rows, path):
    m = meta(w); fps = max(1.0, round(len(rows) / max(m["active_s"], 1e-3), 2)); Hb = 60; ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"656x{492 + Hb}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    nm = {"TP": "TP  correct: stairs found", "FP": "FP  FALSE ALARM", "FN": "FN  MISSED staircase", "TN": "TN  correct: no stairs", "?": "unsure frame (not scored)"}
    for x in rows:
        im = cv2.imread(f"{T}/{w}/left/{x['i']:06d}.jpg"); bar = np.zeros((Hb, 656, 3), np.uint8); bar[:] = tuple(int(v * .35) for v in COL[x["out"]]); cv2.rectangle(im, (0, 0), (655, 491), COL[x["out"]], 6)
        tr = {1: "stairs", 0: "none", -1: "unsure"}[x["truth"]]; ds = f"says STAIRS {x['dir'].upper()}" if x["on"] else "says none"
        cv2.putText(bar, nm[x["out"]], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA); cv2.putText(bar, f"truth: {tr}   detector: {ds}   p={x['p']:.2f}", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(im, f"{w[9:]}  frame {x['i']}  {x['t']:.0f} s  [{meta(w)['scenario']}]", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA); ff.stdin.write(np.vstack([im, bar]).tobytes())
    ff.stdin.close(); ff.wait()


def runs(rows):
    out = []; a = 0
    for k in range(1, len(rows) + 1):
        if k == len(rows) or rows[k]["out"] != rows[a]["out"]: out.append((rows[a]["i"], rows[k - 1]["i"], rows[a]["out"])); a = k
    return out


def pc(v): return "n/a" if v is None else f"{v:.0%}"


if __name__ == "__main__" and sys.argv[1] == "run":
    from nav.depth import StereoDepth
    from nav.stairs import StairDetector
    need = [w for w in WALKS if not os.path.exists(f"{D}/live_{w}.json")]
    if need:
        sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); det = StairDetector(sd)
        for w in need: print("replay", w, flush=True); TS.run_walk(w, sd, det)
    tab = ""; body = ""; tot = dict(TP=0, FP=0, FN=0, TN=0, **{"?": 0}); jall = {}
    for w in WALKS:
        res = json.load(open(f"{D}/live_{w}.json")); rows, c = score(w, res); sid = w[9:]; jall[sid] = dict(counts=c, frames=rows)
        for k in tot: tot[k] += c[k]
        strip(w, rows, f"{C}/stairs_frames_{sid}.png"); video(w, rows, f"{C}/stairs_frames_{sid}.mp4")
        with open(f"{C}/stairs_frames_{sid}.csv", "w", newline="") as f:
            cw = csv.writer(f); cw.writerow(["frame", "time_s", "truth(1=stairs,0=none,-1=unsure)", "detector_on", "detector_dir", "p", "result"]); [cw.writerow([x["i"], x["t"], x["truth"], int(x["on"]), x["dir"] or "", x["p"], x["out"]]) for x in rows]
        m = meta(w); d = f'{c["dir_ok"]} of {c["TP"]}' if c["TP"] else "-"
        tab += f'<tr><td>{sid}</td><td>{m["scenario"]}</td><td>{len(rows)}</td><td>{c["TP"]}</td><td>{c["FP"]}</td><td>{c["FN"]}</td><td>{c["TN"]}</td><td>{c["?"]}</td><td>{pc(c["acc"])}</td><td>{pc(c["prec"])}</td><td>{pc(c["rec"])}</td><td>{d}</td></tr>'
        rr = " ".join(f'<span style="background:{HEX[o]}">{a}&ndash;{b} {o}</span>' if a != b else f'<span style="background:{HEX[o]}">{a} {o}</span>' for a, b, o in runs(rows))
        det_rows = "".join(f'<tr style="background:{HEX[x["out"]]}33"><td>{x["i"]}</td><td>{x["t"]:.0f}</td><td>{ {1: "stairs", 0: "none", -1: "unsure"}[x["truth"]] }</td><td>{("STAIRS " + (x["dir"] or "?").upper()) if x["on"] else "none"}</td><td>{x["p"]:.2f}</td><td><b>{x["out"]}</b></td></tr>' for x in rows)
        body += f'<div class=v><h3>{sid} &middot; <b>{m["scenario"]}</b> <span>{len(rows)} frames, {m["active_s"]:.0f} s &middot; TP {c["TP"]} &middot; FP {c["FP"]} &middot; FN {c["FN"]} &middot; TN {c["TN"]} &middot; unsure {c["?"]}</span></h3><img src="/comparison/stairs_frames_{sid}.png"><video controls preload=metadata src="/comparison/stairs_frames_{sid}.mp4"></video><div class=runs>{rr}</div><p><a href="/comparison/stairs_frames_{sid}.csv">frame-by-frame CSV</a></p><details><summary>every frame (frame, time, truth, detector, p, result)</summary><table class=fr><tr><th>frame</th><th>s</th><th>truth</th><th>detector</th><th>p</th><th>result</th></tr>{det_rows}</table></details></div>'
    k = tot["TP"] + tot["FP"] + tot["FN"] + tot["TN"]
    tab += f'<tr style="font-weight:700"><td>ALL 8 walks</td><td></td><td>{k + tot["?"]}</td><td>{tot["TP"]}</td><td>{tot["FP"]}</td><td>{tot["FN"]}</td><td>{tot["TN"]}</td><td>{tot["?"]}</td><td>{pc((tot["TP"] + tot["TN"]) / k)}</td><td>{pc(tot["TP"] / max(1, tot["TP"] + tot["FP"]))}</td><td>{pc(tot["TP"] / max(1, tot["TP"] + tot["FN"]))}</td><td></td></tr>'
    json.dump(jall, open(f"{D}/frame_eval.json", "w"))
    html = f"""<!doctype html><meta charset=utf-8><title>Staircase detector - frame by frame (2026-12-20)</title><style>body{{font:14px system-ui;background:#111;color:#ddd;max-width:1000px;margin:20px auto;padding:0 12px}}h1,h2{{color:#fff}}table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #333;padding:3px 7px;text-align:right}}th{{background:#222}}td:first-child,td:nth-child(2){{text-align:left}}.note{{background:#1c2430;padding:10px;border-radius:6px;margin:10px 0;line-height:1.45}}.v{{margin:26px 0;border-top:1px solid #333;padding-top:10px}}.v h3 span{{font-weight:400;color:#aaa;font-size:13px}}img,video{{max-width:100%;display:block;margin:6px 0}}video{{width:656px}}.runs span{{display:inline-block;color:#000;border-radius:3px;padding:1px 6px;margin:2px;font-size:12px}}.fr{{font-size:12px}}.fr td,.fr th{{text-align:center}}details{{margin-top:6px}}a{{color:#6cf}}</style>
<h1>Staircase detector: frame by frame, all 8 stairs walks of 2026-12-20</h1>
<div class=note>The <b>live detector</b> (<code>nav/stairs.py</code>, the code in the vest app) was replayed on each walk, with Hailo RAFT-Stereo depth, at the real recording rate. Each frame is compared with a <b>hand label</b>. <b>The labels are my own by-eye labels from the pictures, not independent ground truth</b>, and "unsure" frames (the start or end of a flight, or the view is blocked) are left out of the counts. Prediction = the detector's "staircase ahead" state (smoothed, as the vest would announce it).<br><b>TP</b> staircase and detector says staircase &middot; <b>FP</b> no staircase but detector says staircase (false alarm) &middot; <b>FN</b> staircase but detector says none (missed) &middot; <b>TN</b> no staircase and detector says none.<br>Walks 141430 (first 70 s), 142118 (first 50 s) and 145453 (first 60 s) were part of the detector's training set (the live model was trained on 11 walks), so their numbers are <b>optimistic</b>; the other five were never seen in training.<br>"direction right" counts only the TP frames: how many of them said the direction matching the recording type (stairs_up or stairs_down).</div>
<table><tr><th>walk</th><th>recorded</th><th>frames</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>unsure</th><th>accuracy</th><th>precision</th><th>recall</th><th>direction right</th></tr>{tab}</table>{body}"""
    open(f"{C}/stairs_frames.html", "w").write(html); print(tab.replace("</tr>", "\n")); print("done")
