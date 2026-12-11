#!/usr/bin/env python3
"""Navigation helper main service: stereo cameras -> depth + NPU detection -> hazards -> speech.
Evaluation dashboard on :8080 (see nav/dashboard.py). Owns the cameras (stop camera-server first; systemd unit has Conflicts=)."""
import os, sys, json, time, threading, signal, collections
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from picamera2 import Picamera2
from libcamera import Transform
from nav.depth import StereoDepth
from nav.hazards import Geometry, analyse_zones, analyse_cues, floor_cues, obstacle_mask, thresholds, object_distance, bearing
from nav.arbiter import Arbiter
from nav.floor import analyse_floor, fit_ground, load_mount, save_mount
from nav.speech import Speaker
from nav.dashboard import PAGE

LEFT, RIGHT = 1, 0           # camera indices (calibration/config.py)
SIZE = (656, 492)
PORT = int(os.environ.get("PORT", 8080))
FPS = int(os.environ.get("FPS", 20))
USE_NPU = os.environ.get("USE_NPU", "1") == "1"
QUIET = os.environ.get("QUIET", "0") == "1"          # log instead of speaking
DEBUG = os.environ.get("ENABLE_DEBUG", "0") == "1"   # test hooks (fake covered lens); OFF in the service
STREAMS = ("overlay", "depth", "left", "right")


def log(msg):
    print(time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}", msg, flush=True)


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.status, self.jpegs = {}, {k: None for k in STREAMS}
        self.viewers = {k: 0 for k in STREAMS}
        self.last_ok, self.fps, self.npu_ok = 0.0, 0.0, False
        self.depth, self.level_req, self.mount, self.geo = None, False, None, None
        self.cam_bad, self.valid_frac, self.temp, self.vision, self.force_blind = 0, 1.0, 0.0, "ok", 0.0
        self.events, self.ev_id, self.mute = collections.deque(maxlen=300), 0, False
        self.timing, self.latency_ms, self.t_npu = {}, 0.0, 0.0
        self.verbosity, self.cues, self.sys_lost, self.sys_deg = int(os.environ.get('SPEECH_LEVEL', 0)), [], False, False


S = State()
SPEAKER = None   # created in main so pipeline + watchdog share one audio channel


def emit(kind, text, pri=None, ctx=""):
    """Record a decision / command for the evaluation dashboard."""
    with S.lock:
        S.ev_id += 1
        S.events.append({"id": S.ev_id, "t": time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}",
                         "kind": kind, "pri": pri, "text": text, "ctx": ctx})


def say(text, pri=3, key=None, ctx=""):
    """The single place where instructions leave the system (speech to the earbuds)."""
    muted = QUIET or S.mute
    emit("muted" if muted else "speak", text, pri, ctx)   # words are used for system messages (and, optionally, sparse hazard words)
    log(f"[say p{pri}{' muted' if muted else ''}] {text}")
    if not muted: SPEAKER.say(text, pri, key)


def open_cams():
    cams = {}
    for name, idx in (("left", LEFT), ("right", RIGHT)):
        c = Picamera2(idx)
        c.configure(c.create_video_configuration(
            main={"size": (1640, 1232), "format": "YUV420"}, lores={"size": SIZE, "format": "RGB888"},
            controls={"FrameRate": FPS}, transform=Transform(hflip=True, vflip=True), buffer_count=4))
        c.start(); cams[name] = c
    return cams


# ---------- evaluation renderings (only built when somebody is watching that stream) ----------
def put(img, text, x, y, color=(255, 255, 255), s=0.5):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, color, 1, cv2.LINE_AA)


def depth_color(depth):
    d = np.nan_to_num(depth, nan=0.0)
    col = cv2.applyColorMap(np.clip(255 - (d - 0.4) / 4.6 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    col[d <= 0] = (24, 24, 24)
    return col


def render_depth(depth, sd):
    v = depth_color(depth)
    for y in (sd.y0, sd.y1 - 1): cv2.line(v, (0, y), (v.shape[1], y), (255, 255, 255), 1)
    for i, m in enumerate((0.5, 1, 2, 3, 5)):                      # colour key
        c = depth_color(np.full((1, 1), m, np.float32))[0, 0].tolist(); x = 8 + i * 52
        cv2.rectangle(v, (x, 6), (x + 14, 20), c, -1); put(v, f"{m}m", x + 17, 18, s=0.4)
    return v


def render_overlay(rect, depth, objects, zones, geo, sd, floor, proj=None):
    vis = rect.copy()
    d = np.nan_to_num(depth, nan=0.0)
    col = depth_color(depth); has = (d > 0)[..., None]
    vis = np.where(has, (0.62 * vis + 0.38 * col).astype(np.uint8), vis)
    m = obstacle_mask(depth, geo, proj)
    vis[m] = (0.45 * vis[m] + 0.55 * np.array([60, 60, 255])).astype(np.uint8)       # red = counted as obstacle
    for o in objects:
        x1, y1, x2, y2 = o["box"]; cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        put(vis, f"{o['label']} {o['dist']:.1f}m" if o.get("dist") else f"{o['label']} (no depth)", x1 + 3, max(14, y1 + 14), s=0.45)
    zt = "  ".join(f"{k}:{'clear' if v is None else f'{v:.1f}m'}" for k, v in zones.items())
    put(vis, zt, 8, 18, (0, 255, 255), 0.55)
    if floor and floor.get("drop"): put(vis, f"DROP {floor['drop'][0]:.1f}m", 8, 40, (80, 80, 255), 0.6)
    if floor and floor.get("step_up"): put(vis, f"STEP {floor['step_up'][0]:.1f}m", 8, 62, (0, 200, 255), 0.6)
    return vis


def enc(img, q=65):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


class Latest:
    """Single-slot mailbox: writers overwrite, readers get only unseen items (no queue build-up = no latency)."""
    def __init__(self): self.cv, self.item, self.ver = threading.Condition(), None, 0
    def put(self, x):
        with self.cv: self.item, self.ver = x, self.ver + 1; self.cv.notify_all()
    def get(self, last_ver, timeout=1.0):
        with self.cv:
            self.cv.wait_for(lambda: self.ver != last_ver or not RUN, timeout)
            return self.item, self.ver


def capture_loop(cams, box):
    while RUN:
        try:
            l = cams["left"].capture_array("lores"); r = cams["right"].capture_array("lores"); box.put((l, r, time.time()))
        except Exception as e: log(f"capture error: {e}"); time.sleep(0.5)


def detect_loop(det, rect_box, out):
    ver = 0
    while RUN and det is not None:
        rect, ver = rect_box.get(ver)
        if rect is None: continue
        try:
            t = time.perf_counter(); out["dets"] = det.detect(rect); S.t_npu = (time.perf_counter() - t) * 1000
        except Exception as e:
            log(f"detector error: {e}"); out["dets"] = []; S.npu_ok = False
            say("Object recognition stopped", 2); emit("system", f"detector error: {e}", 2); return


def headline(cues, floor, vision):
    if vision != "ok": return {"level": "lost", "text": "VISION LOST"}
    if not cues: return {"level": "clear", "text": "CLEAR - silent"}
    top = max(cues, key=lambda c: (c["alarm"], c["urg"]))
    w = {"obstacle": "OBSTACLE", "overhead": "HEAD-HEIGHT OBJECT", "drop": "DROP", "moving": "MOVING OBJECT"}[top["kind"]]
    side = "ahead" if abs(top["az"]) <= 14 else ("left" if top["az"] < 0 else "right")
    return {"level": "stop" if top["alarm"] else "caution", "text": f"{'ALARM' if top['alarm'] else 'WARN'} - {w} {side} {top['dist']:.1f} m"}


def jf(v):
    if v is None: return None
    if isinstance(v, (tuple, list)): return [round(float(x), 2) for x in v]
    if isinstance(v, (np.floating, float)): return None if v != v else round(float(v), 2)
    return v


def pipeline():
    global RUN
    sd = StereoDepth(size=SIZE, rows=(0.12, 1.0))      # include the lower rows: that is where the floor is
    geo, arb = Geometry(sd), Arbiter(emit)
    S.geo, S.mount = geo, load_mount()
    if S.mount: geo.set(S.mount["height_m"], S.mount["pitch_deg"]); log(f"mount loaded: {S.mount}")
    else: log("camera not levelled: floor alerts OFF. Stand on a flat, clear floor and open /level")
    det = None
    if USE_NPU:
        try:
            from nav.detector import Detector
            det = Detector(); S.npu_ok = True; log("NPU detector ready")
        except Exception as e:
            log(f"NPU unavailable: {e}"); say("Object recognition unavailable", 2)
    cams = open_cams()
    log(f"cameras up; depth min range {sd.min_depth:.2f} m")
    say("Navigation ready", 3)
    frames, rects, shared = Latest(), Latest(), {"dets": []}
    threads = [threading.Thread(target=capture_loop, args=(cams, frames), daemon=True)]
    if det is not None: threads.append(threading.Thread(target=detect_loop, args=(det, rects, shared), daemon=True))
    for t in threads: t.start()
    n, t0, ver, thr, was_bad = 0, time.time(), 0, thresholds(), False
    last_cues_ev = 0
    try:
        while RUN:
            tw = time.perf_counter(); pair, ver = frames.get(ver)
            if pair is None: continue
            lf, rf, ts = pair; T = {"capture_wait": (time.perf_counter() - tw) * 1000}
            bad = any(f.mean() < 10 or f.std() < 5 for f in (lf, rf)) or time.time() < S.force_blind   # covered / dead / black lens
            S.cam_bad = S.cam_bad + 1 if bad else 0
            t = time.perf_counter(); depth, rect = sd.compute(lf, rf); T["depth"] = (time.perf_counter() - t) * 1000
            S.valid_frac = float(np.isfinite(depth[sd.y0:sd.y1]).mean())
            rects.put(rect)                                   # NPU works on this frame while we do the maths below
            t = time.perf_counter(); proj = geo.project(depth); zones = analyse_zones(depth, geo, proj); T["zones"] = (time.perf_counter() - t) * 1000
            S.depth = depth
            if S.level_req:                                   # self-levelling requested from the web UI
                S.level_req = False
                m = fit_ground(depth, sd)
                if m and m["inlier_frac"] >= 0.35 and abs(m["roll_deg"]) < 8 and 0.6 < m["height_m"] < 2.2 and -5 < m["pitch_deg"] < 45:
                    S.mount = m; save_mount(m); geo.set(m["height_m"], m["pitch_deg"])
                    say(f"Levelled. Camera tilt {m['pitch_deg']:.0f} degrees, height {m['height_m']:.1f} meters", 2, ctx=str(m)); log(f"levelled: {m}")
                else:
                    say("Levelling failed. Stand on a clear flat floor with texture", 2, ctx=str(m)); log(f"level failed: {m}")
            t = time.perf_counter(); floor = analyse_floor(depth, geo, proj=proj) if S.mount else None; T["floor"] = (time.perf_counter() - t) * 1000
            objects = []
            for o in shared["dets"]:                          # latest NPU result (at most one frame old)
                o = dict(o); x1, y1, x2, y2 = o["box"]
                o["dist"] = object_distance(depth, o["box"]); o["bearing"] = bearing((x1 + x2) / 2, sd)
                objects.append(o)
            t = time.perf_counter()
            raw = []
            if S.cam_bad < 2:                                      # a covered lens gives junk depth: sound the SYSTEM cue, not hazards
                if was_bad: emit("info", "hazard sounds resumed"); was_bad = False
                raw = analyse_cues(depth, geo, proj) + floor_cues(floor)
            elif not was_bad:
                was_bad = True; emit("info", "hazard sounds SUPPRESSED: lens covered / no image")
            audio, speech, S.cues = arb.update(raw, time.time(), S.verbosity)
            if not QUIET and not S.mute: SPEAKER.set_cues(audio)      # spatial hazard sounds (guide ch.9)
            for pri, text, key in speech: say(text, pri, key, ctx="sparse hazard speech (level 1)")
            T["policy"] = (time.perf_counter() - t) * 1000
            S.last_ok = time.time(); n += 1; S.latency_ms = (S.last_ok - ts) * 1000
            if n % 10 == 0: S.fps = 10 / (time.time() - t0); t0 = time.time()
            t = time.perf_counter()
            views = {k for k in STREAMS if S.viewers[k] > 0}  # only draw/encode what somebody is watching
            out = {}
            if "overlay" in views: out["overlay"] = enc(render_overlay(rect, depth, objects, zones, geo, sd, floor, proj))
            if "depth" in views: out["depth"] = enc(render_depth(depth, sd))
            if "left" in views: out["left"] = enc(lf)
            if "right" in views: out["right"] = enc(rf)
            T["render"] = (time.perf_counter() - t) * 1000; T["npu"] = S.t_npu
            vis = S.vision
            with S.lock:
                for k in STREAMS: S.jpegs[k] = out.get(k)
                S.timing = {k: round(v, 1) for k, v in T.items()}
                S.status = {
                    "fps": round(S.fps, 1), "latency_ms": round(S.latency_ms, 0), "vision": vis, "valid_frac": round(S.valid_frac, 2),
                    "temp_c": S.temp, "npu": S.npu_ok, "mute": S.mute or QUIET, "mount": S.mount, "timing_ms": S.timing, "thr": thr,
                    "zones": {k: jf(v) for k, v in zones.items()}, "zones_raw": {k: jf(v) for k, v in zones.items()},
                    "floor": ({k: jf(v) for k, v in floor.items()} if floor else "not levelled"),
                    "objects": [{k: jf(v) for k, v in o.items() if k != "box"} for o in objects],
                    "headline": headline(S.cues, floor, vis), "cues": S.cues, "verbosity": S.verbosity}
    finally:
        RUN = False; time.sleep(0.3)
        for c in cams.values(): c.stop()
        if det: det.close()


def read_temp():
    try: return float(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except Exception: return 0.0


def undervolt():
    try:
        for d in os.listdir("/sys/class/hwmon"):
            p = f"/sys/class/hwmon/{d}"
            if open(f"{p}/name").read().strip() == "rpi_volt": return open(f"{p}/in0_lcrit_alarm").read().strip() == "1"
    except Exception: pass
    return False


def sysay(text):
    emit("system", text, 0); say(text, 0)


def watchdog():
    """Never fail silently (guide 1.3/15.8): announce lost vision within ~0.5-1 s, degraded depth, heat, low frame rate.
    Only reads /sys files: spawning processes from the main process after NPU init hangs the NPU."""
    while RUN and S.last_ok == 0: time.sleep(0.2)
    lost, last_lost, ok_since, deg_since, degraded, last_heat, last_slow, t_chk = False, 0, None, None, False, 0, 0, 0
    while RUN:
        time.sleep(0.2); now = time.time()
        bad = (now - S.last_ok > 0.8) or S.cam_bad >= 2
        S.vision = "lost" if bad else "ok"
        if bad:
            ok_since = None
            if not lost or now - last_lost > 8:
                lost, last_lost = True, now; S.sys_lost = True; SPEAKER.set_system(True); sysay("Vision lost. Use caution")
        elif lost:
            ok_since = ok_since or now
            if now - ok_since > 0.5: lost = False; S.sys_lost = False; SPEAKER.set_system(S.sys_deg); sysay("Vision restored")
        if not lost:                                          # depth quality (valid-pixel fraction, guide 13.1 #2)
            if S.valid_frac < 0.04:
                deg_since = deg_since or now
                if now - deg_since > 2.0 and not degraded: degraded = True; S.sys_deg = True; SPEAKER.set_system(True); sysay("Depth unreliable. Use caution")
            else:
                deg_since = None
                if degraded: degraded = False; S.sys_deg = False; SPEAKER.set_system(S.sys_lost); sysay("Depth restored")
        if now - t_chk > 5:                                   # thermal / power / speed (guide 13.1 #8)
            t_chk = now; S.temp = round(read_temp(), 1)
            if (S.temp >= 80 or undervolt()) and now - last_heat > 60:
                last_heat = now; sysay("Warning. System hot or low power. Performance may drop" if S.temp >= 80 else "Warning. Low power supply")
            if 0 < S.fps < 4 and now - last_slow > 60:
                last_slow = now; sysay("Warning. Processing is slow")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, ctype, body):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        try:
            path, _, q = self.path.partition("?")
            if path == "/status":
                with S.lock:
                    st = dict(S.status, vision=S.vision, temp_c=S.temp, mute=S.mute or QUIET, events=list(S.events)[-60:])
                st.setdefault("fps", 0); st.setdefault("zones", {}); st.setdefault("zones_raw", {}); st.setdefault("objects", [])
                st.setdefault("timing_ms", {}); st.setdefault("thr", thresholds()); st.setdefault("floor", "not levelled")
                st.setdefault("latency_ms", 0); st.setdefault("valid_frac", 1); st.setdefault("mount", None); st.setdefault("npu", False)
                st.setdefault("headline", {"level": "clear", "text": "starting..."}); st.setdefault("cues", []); st["verbosity"] = S.verbosity
                self._send(200, "application/json", json.dumps(st).encode())
            elif path.startswith("/stream"):
                name = path.split("/")[2] if path.count("/") >= 2 else "overlay"
                if name not in STREAMS: return self._send(404, "text/plain", b"no such stream")
                self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=F"); self.end_headers()
                last = None; S.viewers[name] += 1
                try:
                    while RUN:
                        j = S.jpegs[name]
                        if j is not None and j is not last:
                            self.wfile.write(b"--F\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n"); last = j
                        time.sleep(0.04)
                finally:
                    S.viewers[name] -= 1
            elif path == "/mute":
                S.mute = q.endswith("on=1"); SPEAKER.set_volume(0.0 if S.mute else 1.0)
                emit("info", "audio MUTED (decisions are still logged)" if S.mute else "audio UNMUTED"); self._send(200, "text/plain", b"ok")
            elif path == "/verbosity":
                S.verbosity = 1 if q.endswith("v=1") else 0
                emit("info", "speech level " + ("1: sparse hazard words + sounds" if S.verbosity else "0: sounds only (words for system messages)")); self._send(200, "text/plain", b"ok")
            elif path == "/test":
                kv = dict(x.split("=") for x in q.split("&") if "=" in x)
                SPEAKER.test(kv.get("kind", "obstacle"), float(kv.get("az", 0)), float(kv.get("urg", 0.6)), kv.get("alarm") == "1")
                emit("info", f"TEST sound {kv.get('kind','obstacle')} az {kv.get('az',0)} urgency {kv.get('urg',0.6)}{' alarm' if kv.get('alarm')=='1' else ''}"); self._send(200, "text/plain", b"ok")
            elif path == "/level":
                S.level_req = True; emit("info", "levelling requested from the dashboard")
                self._send(200, "text/plain", b"Levelling requested - stand on flat clear floor, hold still. Result is spoken and logged.")
            elif DEBUG and path.startswith("/debug/blind"):
                S.force_blind = time.time() + 3.0; log("DEBUG: fake covered lens for 3 s"); self._send(200, "text/plain", b"ok")
            elif path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.encode())
            else:
                self._send(404, "text/plain", b"not found")
        except (BrokenPipeError, ConnectionResetError):
            pass


RUN = True
def stop(*_):
    global RUN; RUN = False


if __name__ == "__main__":
    SPEAKER = Speaker(log=log)
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=watchdog, daemon=True).start()
    log(f"dashboard on http://0.0.0.0:{PORT}")
    try:
        pipeline()
    finally:
        log("shutdown complete")
        os._exit(0)   # skip interpreter teardown (hailort/picamera2 can crash during it and wedge the NPU)
