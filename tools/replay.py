#!/usr/bin/env python3
"""Score a recorded walk.   python3 -I tools/replay.py captures/walks/<folder> [--rerun] [--out DIR]

default : report what the vest actually did live (decisions.jsonl).
--rerun : feed the saved stereo pairs through the CURRENT code again (depth filter, auto-level, hazards, arbiter, steer)
          so a fix can be checked on the same walk before it is deployed.  Needs the NPU-free path only (detections are not used for decisions).

Output: sound events (contiguous runs where a beep/speech was produced) with frame numbers + saved snapshots, and
a per-segment score against the marks you tapped in /record (mark = state from that tap until the next one).
Expected behaviour per segment:  clear_walk -> silent | obstacle_ahead -> steer/stop+alarm | obstacle_left/right, passing_beside -> mild (no alarm, no stop)."""
import os, sys, json, argparse, time
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def load(d):
    meta = json.load(open(os.path.join(d, "meta.json"))); recs, marks = [], []
    for line in open(os.path.join(d, "decisions.jsonl")):
        try: j = json.loads(line)
        except Exception: continue            # a torn last line after a crash
        (marks if "mark" in j else recs).append(j["mark"] if "mark" in j else j)
    return meta, recs, marks


NG_PCT = float(os.environ.get('NEURAL_PCT', 75))
def ng_dump(i, lf, dbg, rel, d):
    """debug picture: left image | neural map (nearest 25% outlined) | stereo cue masks over the neural map, with % of each mask inside the nearest 25%"""
    big = cv2.resize(rel.astype(np.float32), (656, 492)); thr = np.percentile(big[int(0.12 * 492):], NG_PCT); near = (big >= thr).astype(np.uint8)
    nm = cv2.applyColorMap(cv2.normalize(big, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cs, _ = cv2.findContours(near, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(nm, cs, -1, (255, 255, 255), 2)
    ov = nm.copy(); txt = []
    for name, mk in dbg:
        f = float((mk & (near > 0)).sum()) / max(1, float(mk.sum())); ov[mk] = (0.4 * ov[mk] + 0.6 * np.array([0, 255, 0])).astype(np.uint8); txt.append(f"{name}:{f:.0%}")
    L = cv2.resize(lf, (656, 492)); cv2.putText(ov, " ".join(txt) or "no stereo cue", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    os.makedirs(os.environ.get('NG_OUT', '.'), exist_ok=True); cv2.imwrite(os.path.join(os.environ.get('NG_OUT', '.'), f"{os.path.basename(os.path.normpath(d))}_{i}.jpg"), np.hstack([L, nm, ov]))

def rerun(d, recs, meta, hook=None):
    from nav import neuralgate as NGATE
    from nav.depth import StereoDepth
    from nav.hazards import Geometry, analyse_zones, analyse_cues, floor_cues, unlevelled_filter, WEDGE
    from nav.arbiter import Arbiter, Steer, Gate
    from nav.floor import analyse_floor, fit_ground
    for k, v in meta.get("wedge", {}).items(): WEDGE[k] = v
    SIZE = tuple(meta.get("size", (656, 492)))
    import hashlib
    ver = hashlib.md5(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nav", "depth.py"), "rb").read()).hexdigest()[:8]
    FUSE = os.environ.get("FUSE", "") ; relc = None
    if FUSE:
        relc = np.load(os.path.join(d, "rel_cache.npz"))["rel"]; assert len(relc) == len(recs)
    CT = os.environ.get("CACHE_TAG", "")
    cpath = os.path.join(d, "depth_cache%s.npz" % ("_" + FUSE if FUSE else "") if not CT else "depth_cache_%s.npz" % CT); cache = None
    if hook is None and os.path.exists(cpath):
        z = np.load(cpath)
        if str(z["ver"]) == ver and len(z["depth"]) == len(recs): cache = z["depth"]
    store = []; fus = []
    sd = StereoDepth(size=SIZE, rows=(0.12, 1.0)); geo = Geometry(sd); arb, steer, gate = Arbiter(lambda *a, **k: None), Steer(), Gate()
    mount, lvl, out = None, [], []
    from nav.quality import BlurGate
    NG = None
    if os.environ.get('NEURAL_GATE', '0') == '1':
        z = np.load(os.path.join(d, '..', '..', 'neural', os.path.basename(os.path.normpath(d)) + '.npz')); NG = {'ix': {int(i): n for n, i in enumerate(z['ids'])}, 'rel': z['rel']}
    bg = BlurGate() if os.environ.get('BLUR_GATE', '1') == '1' else None
    for n, r in enumerate(recs):
        if cache is not None: depth = cache[n].astype(np.float32); rect = None
        else:
            lf = cv2.imread(os.path.join(d, "left", f"{r['i']:06d}.jpg")); rf = cv2.imread(os.path.join(d, "right", f"{r['i']:06d}.jpg"))
            depth, rect = sd.compute(lf, rf, rel=None if relc is None else relc[n]); fus.append(sd.fusion)
            if hook is None: store.append(depth.astype(np.float16))
        proj = geo.project(depth)
        if not mount and n % 6 == 0:
            m = fit_ground(depth, sd)
            ok = m and m["inlier_frac"] >= 0.35 and abs(m["roll_deg"]) < 8 and 0.6 < m["height_m"] < 2.2 and 3 < m["pitch_deg"] < 45
            lvl = (lvl + [m])[-6:] if ok else []
            if len(lvl) == 6 and np.std([x["pitch_deg"] for x in lvl]) < 1.5 and np.std([x["height_m"] for x in lvl]) < 0.06:
                mount = {k: float(np.median([x[k] for x in lvl])) for k in ("height_m", "pitch_deg", "roll_deg", "inlier_frac")}; geo.set(mount["height_m"], mount["pitch_deg"])
        floor = analyse_floor(depth, geo, proj=proj) if mount else None
        blurred = bool(bg) and bg.update(cv2.imread(os.path.join(d, 'left', f"{r['i']:06d}.jpg")))[0]
        if blurred: raw = []
        else:
            dbg = [] if NG else None; raw = analyse_cues(depth, geo, proj, dbg) + floor_cues(floor)
            if NG and r['i'] in NG['ix']: raw = NGATE.gate(raw, dbg, NG['rel'][NG['ix'][r['i']]])[0]
            if NG and os.environ.get('NG_DUMP') and r['i'] in NG['ix'] and str(r['i']) in os.environ['NG_DUMP'].split(','): ng_dump(r['i'], cv2.imread(os.path.join(d, 'left', f"{r['i']:06d}.jpg")), dbg, NG['rel'][NG['ix'][r['i']]], d)
        if not mount: raw = unlevelled_filter(raw, depth, geo, proj)[0]
        if bg and not blurred: raw = bg.hold(raw)
        audio, speech, cues = arb.update(gate.filter(raw) + steer.decide(raw), r["ts"], 1)
        if hook: hook(r, lf, rect, depth, zones_of(depth, geo, proj), geo)
        out.append(dict(r, raw=raw, audio=audio, speech=speech, cues=cues, levelled=bool(mount), blurred=blurred, motion_blur=bool(bg and bg.motion), mount=(mount['height_m'], mount['pitch_deg']) if mount else None))
        if n % 20 == 0: print(f"  rerun {n}/{len(recs)}", file=sys.stderr)
    if store and len(store) == len(recs):
        np.savez(cpath + ".tmp.npz", depth=np.stack(store), ver=ver); os.replace(cpath + ".tmp.npz", cpath)      # atomic: a power cut never leaves a half-written cache
    if fus and fus[0] is not None or any(fus): print('FUSION ok-frames %d/%d  median inlier %.2f  dropped %.2f  filled %.3f' % (sum(1 for f in fus if f and f['ok']), len(fus), np.median([f['inlier'] for f in fus if f]), np.median([f['dropped'] for f in fus if f and f['ok']] or [0]), np.median([f['filled'] for f in fus if f and f['ok']] or [0])))
    return out


def zones_of(depth, geo, proj):
    from nav.hazards import analyse_zones
    return analyse_zones(depth, geo, proj)


def events(recs):
    """Contiguous runs where something audible happened."""
    ev, cur = [], None
    for r in recs:
        kinds = {c["kind"] for c in r["audio"]} | {c["kind"] for c in r["cues"] if c["kind"] in ("steer", "stop")}
        talk = [s[1] for s in r["speech"]]
        if kinds or talk:
            if cur is None or r["ts"] - cur["t1"] > 1.0: cur = {"i0": r["i"], "t0": r["ts"], "kinds": set(), "dmin": 9.9, "alarm": False, "speech": [], "worst": r["i"]}; ev.append(cur)
            cur["t1"], cur["i1"] = r["ts"], r["i"]; cur["kinds"] |= kinds; cur["speech"] += talk
            for c in r["audio"] + r["cues"]:
                if c.get("dist", 9) < cur["dmin"]: cur["dmin"], cur["worst"] = c["dist"], r["i"]
                cur["alarm"] |= bool(c.get("alarm"))
    return ev


def segments(marks, t_end, t0):
    segs, cur = [], None
    for m in marks:
        if m["label"] == "note": continue
        if cur: cur["t1"] = m["t"]
        cur = {"label": m["label"], "t0": m["t"], "t1": t_end}; segs.append(cur)
    return segs


SCORES = []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("walk"); ap.add_argument("--rerun", action="store_true"); ap.add_argument("--out")
    a = ap.parse_args(); d = a.walk
    meta, recs, marks = load(d)
    if not recs: sys.exit("no frames in this recording")
    t0, t1 = recs[0]["ts"], recs[-1]["ts"]; dur = t1 - t0
    if a.rerun: recs = rerun(d, recs, meta)
    out = a.out or os.path.join(d, "report" + ("_rerun" if a.rerun else "")); os.makedirs(out, exist_ok=True)
    ev = events(recs)
    gaps = [recs[k + 1]["ts"] - recs[k]["ts"] for k in range(len(recs) - 1)]
    print(f"\n== {os.path.basename(os.path.abspath(d))}  scenario={meta.get('scenario')}  {'RERUN with current code' if a.rerun else 'as it ran live'}")
    print(f"{len(recs)} frames, {dur:.0f} s, {len(recs)/max(dur,1):.1f} fps (dropped when recording: {meta.get('frames_dropped')}), worst frame gap {max(gaps) if gaps else 0:.2f} s")
    lv = np.mean([r.get("levelled", False) for r in recs]); print(f"camera levelled for {lv*100:.0f}% of the walk")
    sound_t = sum(e["t1"] - e["t0"] + 0.3 for e in ev)
    print(f"{len(ev)} sound events, audible ~{sound_t:.0f} s ({sound_t/max(dur,1)*100:.0f}% of the walk)")
    for k, e in enumerate(ev, 1):
        img = cv2.imread(os.path.join(d, "left", f"{e['worst']:06d}.jpg"))
        if img is not None:
            cv2.putText(img, f"#{k} frame {e['worst']} {','.join(sorted(e['kinds']))} {e['dmin']:.2f} m", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imwrite(os.path.join(out, f"event_{k:02d}_frame{e['worst']}.jpg"), img)
        print(f"  #{k:<2} t={e['t0']-t0:6.1f}s  {e['t1']-e['t0']+0.3:4.1f}s  frames {e['i0']}-{e['i1']}  {'+'.join(sorted(e['kinds'])):<22} nearest {e['dmin']:.2f} m  {'ALARM ' if e['alarm'] else ''}{'; '.join(dict.fromkeys(e['speech']))[:70]}")
    ann = os.path.join(d, "annotations.json")
    if os.path.exists(ann):                       # frame-level score against the inferred reference
        A = json.load(open(ann)); T = {}
        for sg in A["segments"]:
            for r in recs:
                if sg["f0"] <= r["i"] <= sg["f1"]: T[r["i"]] = sg["label"] == "obstacle_ahead"
        ids = [r["i"] for r in recs]; tol = 3
        snd = {r["i"]: bool([c for c in r["audio"] + r["cues"] if c["kind"] in ("obstacle", "steer", "stop", "drop", "overhead", "step")]) for r in recs}
        fa = [i for k, i in enumerate(ids) if snd[i] and not any(T.get(j) for j in ids[max(0, k - tol):k + tol + 1])]
        ms = [i for k, i in enumerate(ids) if T.get(i) and not any(snd[j] for j in ids[max(0, k - tol):k + tol + 1])]
        nT = sum(T.values()); print(f"\nFRAME SCORE (tolerance +-{tol} frames): false-alarm frames {len(fa)}/{len(ids)-nT} clear frames ({100*len(fa)/max(1,len(ids)-nT):.0f}%), missed obstacle frames {len(ms)}/{nT}" + (f" ({100*len(ms)/nT:.0f}%)" if nT else ""))
        SCORES.append((os.path.basename(os.path.abspath(d)), len(fa), len(ids) - nT, len(ms), nT))
    if os.path.exists(ann):                       # frame-range labels written after reviewing the video
        by_i = {r["i"]: r["ts"] for r in recs}
        marks = [{"t": by_i.get(x["f0"], t0), "label": x["label"]} for x in json.load(open(ann))["segments"]]
    segs = segments(marks, t1, t0) if not os.path.exists(ann) else []      # per-segment marks scoring is only for live-tapped marks; annotated walks use the frame score above
    if segs:
        print("\nScore vs your marks (expected: clear=silent, ahead=steer/stop+alarm, left/right/beside=mild nudge only):")
        bad = 0
        for s in segs:
            es = [e for e in ev if e["t1"] >= s["t0"] and e["t0"] <= s["t1"]]; kinds = set().union(*[e["kinds"] for e in es]) if es else set()
            alarm, stop = any(e["alarm"] for e in es), "stop" in kinds
            if s["label"] == "clear_walk": ok = not es; why = "silent" if ok else "FALSE ALARM " + "+".join(sorted(kinds))
            elif s["label"] == "obstacle_ahead": ok = bool(es); why = ("warned" + (" with alarm" if alarm else "")) if ok else "MISSED (silent)"
            else: ok = bool(es) and not stop; why = ("mild nudge" + (" but ALARM (too aggressive)" if alarm else "")) if ok else ("MISSED (silent)" if not es else "STOP (should only nudge)")
            ok = ok and not (s["label"] in ("obstacle_left", "obstacle_right", "passing_beside") and alarm)
            bad += not ok; print(f"  [{'ok ' if ok else 'BAD'}] {s['label']:<15} {s['t0']-t0:6.1f}-{s['t1']-t0:6.1f}s  {why}")
        print(f"{len(segs)-bad}/{len(segs)} segments as expected")
    elif meta.get("scenario") == "clear_indoor":
        print(f"\nclear_indoor walk: EVERY event above is a false positive -> {len(ev)} false alarm(s). Look at the snapshots in {out}/")
    print(f"\nsnapshots: {out}")


if __name__ == "__main__": main()
