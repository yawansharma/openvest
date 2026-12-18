#!/usr/bin/env python3
"""One video per recorded walk: camera frame | obstacle detection | RAFT-Stereo depth, with the vest's guidance sounds as the audio track.
Everything is the vest's own logic run on the saved frames:  RAFT depth -> cue finder / level / gate / steer / arbiter (tools.replay.rerun, blur gate OFF, as on the /review page)
-> the same audio engine as the vest (nav/audio_daemon.Engine: spatial beeps with ITD/ILD, distance = pitch+loudness, one beep at a time, speech 'Move slightly left' ... ducking the beeps)
stepped offline in 20 ms blocks on the recorded timestamps, then mixed with the video by ffmpeg.
usage (20-core PC):  python3 -I tools/make_walk_videos.py <walk>      output: walk_videos/<walk>_guidance.mp4  (+ .json summary)
Speech wavs come from espeak-ng (speech_wav/, made on the Pi; the PC has no espeak): same voice/speed as the vest."""
import os, sys, re, json, wave, subprocess, argparse, cv2, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
cv2.setNumThreads(int(os.environ.get("CV_THREADS", "4")))
from tools.replay import load, rerun
from tools.build_review_raft import raft_depth_cache, W, RAFT
from nav.depth import StereoDepth
from nav.hazards import Geometry, analyse_cues
from nav.audio_daemon import Engine, CH
from nav.sound import SR
OUTD = os.path.join(ROOT, "walk_videos") + "/"
MODEL = os.environ.get("MODEL", "raft"); NAME = {"raft": "RAFT-STEREO", "ffs": "FAST-FOUNDATIONSTEREO"}[MODEL]; GATE = os.environ.get("NEURAL_GATE", "0") == "1"; SUF = ("_guidance" if MODEL == "raft" else "_ffs_guidance") if not GATE else "_%s_da_guidance" % MODEL
FPS = 10; PW, PH = 560, 420; HUD = 160; WT = PW * 3; HT = PH + HUD + 34


def speech_pcm(text):
    f = os.path.join(ROOT, "speech_wav", re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") + ".wav")
    with wave.open(f) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768; sr = w.getframerate()
    y = np.interp(np.arange(int(len(x) * SR / sr)) / (SR / sr), np.arange(len(x)), x).astype(np.float32)
    return np.stack([y, y], 1)


def render_audio(recs, t0, dur):
    """Step the vest's audio engine through the walk exactly as the live process is driven: each frame replaces the active cues (they expire 0.8 s after the last update), each speech line is queued by priority."""
    eng = Engine(); n = int(dur * SR / CH) + 1; out = np.zeros((n * CH, 2), np.float32); k = 0
    for b in range(n):
        t = b * CH / SR
        while k < len(recs) and recs[k]["t"] <= t:
            r = recs[k]; tr = r["t"]; k += 1
            with eng.lock:
                eng.cues = {c["id"]: c for c in r["audio"]}; eng.cue_t = tr
                for pri, text, _key in r["speech"]:
                    pcm = speech_pcm(text)
                    if eng.speech is None or pri < eng.speech_pri: eng.set_speech(pcm, pri)
                    else: eng.pending[pri] = (pcm, tr)
        out[b * CH:(b + 1) * CH] = eng.render(t)
    return out[:int(dur * SR)]


def depth_rgb(dep):
    """same colours as the depth videos: log scale 0.4 m (red) .. 10 m (dark blue), grey = no value"""
    d = dep.astype(np.float32); ok = np.isfinite(d) & (d > 0)
    v8 = ((np.log(10) - np.log(np.clip(np.where(ok, d, 10), 0.4, 10))) / (np.log(10) - np.log(0.4)) * 255).astype(np.uint8)
    im = cv2.applyColorMap(v8, cv2.COLORMAP_TURBO); im[~ok] = (40, 40, 40); return im


def put(im, txt, org, sc=0.55, col=(255, 255, 255), th=1, bg=True):
    if bg:
        (w, h), b = cv2.getTextSize(txt, 0, sc, th); cv2.rectangle(im, (org[0] - 3, org[1] - h - 4), (org[0] + w + 3, org[1] + b), (0, 0, 0), -1)
    cv2.putText(im, txt, org, 0, sc, col, th, cv2.LINE_AA)


def side_txt(az): return "LEFT earbud" if az < -20 else "RIGHT earbud" if az > 20 else "BOTH ears (ahead)"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("walk"); a = ap.parse_args()
    w = a.walk; d = W + w; meta, recs, _ = load(d); sd = StereoDepth(size=tuple(meta.get("size", (656, 492))), rows=(0.12, 1.0)); geo = Geometry(sd)
    z = np.load(RAFT + w + "_%s.npz" % MODEL); last_id = int(z["ids"][-1]); raft_ids = {int(i) for i in z["ids"]}; del z
    recs = [r for r in recs if r["i"] <= last_id]
    cp = d + "/depth_cache_%s.npz" % MODEL
    if not os.path.exists(cp): raft_depth_cache(d, [r for r in load(d)[1] if r["i"] <= last_id], sd, MODEL)
    full = np.load(cp)["depth"]; assert len(full) >= len(recs); dr = full[:len(recs)]
    os.environ["CACHE_TAG"] = MODEL; os.environ["BLUR_GATE"] = "0"
    if len(full) != len(recs): raise SystemExit("RAFT depth cache length differs from the frame list: delete depth_cache_raft.npz and rerun")
    out = rerun(d, recs, meta); t0 = recs[0]["ts"]
    for r in out: r["speech"] = []                                              # beeps only: no spoken words
    gaps = []; shift = 0.0                                                     # a pause in the recording longer than 2 s is cut to 1 s (frozen picture, silence) so the video does not sit still
    for k, r in enumerate(out):
        if k and r["ts"] - out[k - 1]["ts"] > 2.0:
            gaps.append((out[k - 1]["ts"] - t0 - shift + 0.3, r["ts"] - out[k - 1]["ts"])); shift += r["ts"] - out[k - 1]["ts"] - 1.0
        r["t"] = r["ts"] - t0 - shift
    dur = out[-1]["t"] + 0.5
    os.makedirs(OUTD, exist_ok=True)
    print(w, "frames", len(recs), "%.1f s" % dur, "rendering audio...", flush=True)
    aud = render_audio(out, t0, dur); wav = OUTD + w + SUF + ".wav"
    with wave.open(wav, "wb") as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((np.clip(aud, -1, 1) * 32767).astype("<i2").tobytes())
    if GATE:
        from nav.neuralgate import near_mask, PCT
        zn = np.load(f"{W}../neural/{w}.npz"); nix = {int(i): n for n, i in enumerate(zn["ids"])}; nrel = zn["rel"]
    ts = np.array([r["t"] for r in out]); nvid = int(dur * FPS)
    # per-recorded-frame status for the timeline
    stat = []
    for r in out:
        steer = []
        stat.append(1 if r["audio"] else 0)      # 1 = beeping
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WT}x{HT}", "-r", str(FPS), "-i", "-", "-i", wav, "-t", f"{nvid / FPS:.3f}",
           "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p", "-threads", "4", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", OUTD + w + SUF + ".mp4"]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE); cache = {}; last_say = ("", -9.0); speaking_until = -9.0
    for v in range(nvid):
        t = v / FPS; n = int(np.searchsorted(ts, t, side="right")) - 1; n = max(0, n); r = out[n]; i = r["i"]
        if n not in cache:
            cache.clear(); L = cv2.imread(f"{d}/left/{i:06d}.jpg"); R = cv2.imread(f"{d}/right/{i:06d}.jpg")
            if L.shape[1] != sd.size[0]: L = cv2.resize(L, sd.size); R = cv2.resize(R, sd.size)
            geo.set(*(r["mount"] or (1.3, 0.0))); rect, _ = sd.rectify(L, R); dep = dr[n].astype(np.float32); dbg = []; cues = analyse_cues(dep, geo, None, dbg)
            sounded = None
            for c in r["audio"]:
                cand = [(abs(q["dist"] - c["dist"]), k) for k, q in enumerate(cues) if q["kind"] == c["kind"]]
                if cand: sounded = min(cand)[1]
            det = rect.copy()
            for k, (q, (_, mk)) in enumerate(zip(cues, dbg)):
                hot = k == sounded; det[mk] = (0.45 * det[mk] + 0.55 * np.array([0, 0, 255] if hot else [0, 215, 255])).astype(np.uint8)
                cs, _h = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(det, cs, -1, (0, 0, 255) if hot else (0, 215, 255), 2 if hot else 1)
                if hot:
                    ys, xs = np.nonzero(mk); cx, cy = int(xs.mean()), int(ys.min()); put(det, f"{q['kind']} {q['dist']:.1f} m", (max(4, min(cx - 50, 520)), max(48, cy - 6)), 0.6, (255, 255, 255), 2)
            if GATE and i in nix:                                                  # outline of what Depth Anything V2 calls nearest
                cs, _h = cv2.findContours(near_mask(nrel[nix[i]]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(det, cs, -1, (255, 255, 0), 2)
            raw_l = cv2.resize(L, sd.size); dm = depth_rgb(dep)
            a1, a2, a3 = (cv2.resize(x, (PW, PH), interpolation=cv2.INTER_AREA) for x in (raw_l, det, dm))
            for im, tt in ((a1, "RAW CAMERA (left, as recorded)"), (a2, ("OBSTACLE DETECTION (red sounding, yellow silent, cyan = DAv2 nearest %d%%)" % (100 - int(PCT))) if GATE else "OBSTACLE DETECTION (red = sounding, yellow = seen, silent)"), (a3, NAME + " DEPTH  (red 0.4 m ... blue 10 m, grey = none)")):
                put(im, tt, (6, 20), 0.5, (255, 255, 255))
            # colour bar on the depth panel
            for x in range(200):
                zz = np.exp(np.log(0.4) + (np.log(10) - np.log(0.4)) * x / 199.0); cv2.line(a3, (PW - 214 + x, PH - 16), (PW - 214 + x, PH - 6), tuple(int(c) for c in depth_rgb(np.array([[zz]]))[0, 0]), 1)
            for m in (0.5, 1, 2, 5, 10): cv2.putText(a3, f"{m:g}", (PW - 214 + int(199 * (np.log(m) - np.log(0.4)) / (np.log(10) - np.log(0.4))) - 6, PH - 20), 0, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            cache[n] = np.hstack([a1, a2, a3])
        top = cache[n].copy(); hud = np.full((HUD + 34, WT, 3), 24, np.uint8)
        # --- what the person hears right now
        au = r["audio"]; steer = []
        for pri, text, _k in r["speech"]:
            if ts[n] <= t: last_say = (text, ts[n])
        say = last_say[0] if t - last_say[1] < 2.5 else ""
        bx, by = 20, 18
        cv2.putText(hud, "WHAT THE PERSON HEARS", (bx, by + 8), 0, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        azq = au[0]["az"] if au else None
        for k, (nm, x0) in enumerate((("LEFT", 20), ("BOTH", 130), ("RIGHT", 240))):
            on = azq is not None and ((azq < -20 and k == 0) or (abs(azq) <= 20 and k == 1) or (azq > 20 and k == 2))
            cv2.rectangle(hud, (x0, 38), (x0 + 100, 84), (40, 40, 220) if on else (60, 60, 60), -1 if on else 2); cv2.putText(hud, nm, (x0 + 18, 68), 0, 0.7, (255, 255, 255) if on else (110, 110, 110), 2, cv2.LINE_AA)
        if au:
            c = au[0]; fq = 500.0 * 3.0 ** max(0.0, min(1.0, (1.0 - c["dist"]) / 0.6)) if c["kind"] == "obstacle" else None
            line = f"{c['kind']} beeps  {c['dist']:.2f} m   {side_txt(c['az'])}" + ("   ALARM (faster)" if c.get("alarm") else "") + (f"   pitch {fq:.0f} Hz (closer = higher, louder)" if fq else "")
            put(hud, line, (20, 112), 0.6, (80, 200, 255), 1, bg=False)
        else: put(hud, "silent", (20, 112), 0.6, (140, 140, 140), 1, bg=False)
        if steer:
            s = steer[0]; msg = "STOP - both sides blocked" if s["kind"] == "stop" else "MOVE " + ("LEFT" if s["az"] < 0 else "RIGHT")
            cv2.putText(hud, msg, (400, 70), 0, 1.4, (0, 215, 255), 3, cv2.LINE_AA)
        if say: cv2.putText(hud, "spoken:  \"%s\"" % say, (20, 140), 0, 0.7, (120, 255, 120), 2, cv2.LINE_AA)
        info = f"t = {t:5.1f} s   frame #{i}   depth from model frame #{max(j for j in raft_ids if j <= i)}"
        cv2.putText(hud, info, (WT - 560, 26), 0, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
        # --- whole-walk timeline
        x0, x1, y0, y1 = 20, WT - 20, 160, 176; hud[y0:y1, x0:x1] = (50, 50, 50)
        for k in range(len(out)):
            xa = x0 + int((x1 - x0) * ts[k] / dur); xb = x0 + int((x1 - x0) * (ts[k + 1] if k + 1 < len(ts) else dur) / dur)
            if stat[k] & 1: hud[y0:(y0 + y1) // 2, xa:max(xb, xa + 1)] = (0, 0, 220)
            if stat[k] & 2: hud[(y0 + y1) // 2:y1, xa:max(xb, xa + 1)] = (0, 190, 255)
        px = x0 + int((x1 - x0) * t / dur); cv2.line(hud, (px, y0 - 4), (px, y1 + 4), (255, 255, 255), 2)
        cv2.putText(hud, "walk timeline:  red = beeping   (%s run offline on the PC;" % NAME.title() + " vest logic, blur gate off; counts are not accuracy)", (20, y1 + 14), 0, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
        for g0, gl in gaps:
            if g0 <= t < g0 + 1.0: put(top, "recording paused here for %.0f s (cut out of this video)" % gl, (PW // 2 - 40, PH // 2), 0.8, (0, 215, 255), 2)
        ff.stdin.write(np.vstack([top, hud])[:HT].tobytes())
    ff.stdin.close(); rc = ff.wait()
    summ = {"walk": w, "scenario": meta.get("scenario", ""), "recorded_frames": len(recs), "seconds": round(dur, 1), "video_fps": FPS, "frames_beeping": int(sum(1 for s in stat if s & 1)),
            "frames_with_move_or_stop": int(sum(1 for s in stat if s & 2)), "recording_pauses_cut": [[round(g[0], 1), round(g[1], 1)] for g in gaps], "speech_lines": [[round(r["t"], 1), x[1]] for r in out for x in r["speech"]], "ffmpeg_rc": rc}
    json.dump(summ, open(OUTD + w + SUF + ".json", "w"), indent=1); os.remove(wav)
    print(w, "done rc", rc, "beeping frames", summ["frames_beeping"], "move/stop frames", summ["frames_with_move_or_stop"], "speech", len(summ["speech_lines"]), flush=True)


if __name__ == "__main__": main()
