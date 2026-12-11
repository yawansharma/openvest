#!/usr/bin/env python3
"""Navigation helper main service: stereo cameras -> depth + NPU detection -> hazards -> speech. Debug web UI on :8080.
Owns the cameras (stop camera-server first; systemd unit has Conflicts=)."""
import os, sys, json, time, threading, signal
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from picamera2 import Picamera2
from libcamera import Transform
from nav.depth import StereoDepth
from nav.hazards import Geometry, analyse_zones, object_distance, bearing, AlertPolicy
from nav.floor import analyse_floor, fit_ground, load_mount, save_mount
from nav.speech import Speaker

LEFT, RIGHT = 1, 0           # camera indices (calibration/config.py)
SIZE = (656, 492)
PORT = int(os.environ.get("PORT", 8080))
FPS = int(os.environ.get("FPS", 20))
USE_NPU = os.environ.get("USE_NPU", "1") == "1"
QUIET = os.environ.get("QUIET", "0") == "1"      # log instead of speaking
DEBUG = os.environ.get("ENABLE_DEBUG", "0") == "1"   # test hooks (fake covered lens); OFF in the service


def log(msg):
    print(time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}", msg, flush=True)


class State:
    def __init__(self):
        self.jpeg, self.status, self.lock = None, {}, threading.Lock()
        self.last_ok, self.fps, self.npu_ok, self.viewers = 0.0, 0.0, False, 0
        self.depth, self.level_req, self.mount, self.geo = None, False, None, None
        self.cam_bad, self.valid_frac, self.temp, self.vision, self.force_blind = 0, 1.0, 0.0, "ok", 0.0


S = State()
SPEAKER = None   # created in main so pipeline + watchdog share one audio channel


def open_cams():
    cams = {}
    for name, idx in (("left", LEFT), ("right", RIGHT)):
        c = Picamera2(idx)
        c.configure(c.create_video_configuration(
            main={"size": (1640, 1232), "format": "YUV420"}, lores={"size": SIZE, "format": "RGB888"},
            controls={"FrameRate": FPS}, transform=Transform(hflip=True, vflip=True), buffer_count=4))
        c.start(); cams[name] = c
    return cams


def annotate(rect, depth, objects, zones):
    vis = rect.copy()
    d = np.nan_to_num(depth, nan=0.0)
    col = cv2.applyColorMap(np.clip(255 - d * 50, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    mask = (d > 0)[..., None]
    vis = np.where(mask, (0.45 * vis + 0.55 * col).astype(np.uint8), vis)
    for o in objects:
        x1, y1, x2, y2 = o["box"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        t = f"{o['label']} {o['dist']:.1f}m" if o.get("dist") else o["label"]
        cv2.putText(vis, t, (x1 + 3, max(14, y1 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    zt = "  ".join(f"{k}:{'-' if v is None else f'{v:.1f}m'}" for k, v in zones.items())
    cv2.putText(vis, zt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return vis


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
        try: box.put((cams["left"].capture_array("lores"), cams["right"].capture_array("lores")))
        except Exception as e: log(f"capture error: {e}"); time.sleep(0.5)


def detect_loop(det, rect_box, out, say):
    ver = 0
    while RUN and det is not None:
        rect, ver = rect_box.get(ver)
        if rect is None: continue
        try: out["dets"] = det.detect(rect)
        except Exception as e:
            log(f"detector error: {e}"); out["dets"] = []; S.npu_ok = False
            say("Object recognition stopped", 2); return


def pipeline():
    global RUN
    sd = StereoDepth(size=SIZE, rows=(0.12, 1.0))      # include the lower rows: that is where the floor is
    geo, policy = Geometry(sd), AlertPolicy()
    S.geo, S.mount = geo, load_mount()
    if S.mount: geo.set(S.mount["height_m"], S.mount["pitch_deg"]); log(f"mount loaded: {S.mount}")
    else: log("camera not levelled: floor alerts OFF. Stand on a flat, clear floor and open /level")
    speaker = SPEAKER
    say = (lambda t, p=3, k=None: log(f"[say p{p}] {t}")) if QUIET else speaker.say
    det = None
    if USE_NPU:
        try:
            from nav.detector import Detector
            det = Detector(); S.npu_ok = True; log("NPU detector ready")
        except Exception as e:
            log(f"NPU unavailable: {e}")
            say("Object recognition unavailable", 2)
    cams = open_cams()
    log(f"cameras up; depth min range {sd.min_depth:.2f} m")
    say("Navigation ready", 3)
    frames, rects, shared = Latest(), Latest(), {"dets": []}
    threads = [threading.Thread(target=capture_loop, args=(cams, frames), daemon=True)]
    if det is not None: threads.append(threading.Thread(target=detect_loop, args=(det, rects, shared, say), daemon=True))
    for t in threads: t.start()
    n, t0, ver = 0, time.time(), 0
    try:
        while RUN:
            pair, ver = frames.get(ver)
            if pair is None: continue
            bad = any(f.mean() < 10 or f.std() < 5 for f in pair) or time.time() < S.force_blind   # covered / dead / black lens
            S.cam_bad = S.cam_bad + 1 if bad else 0
            depth, rect = sd.compute(*pair)
            S.valid_frac = float(np.isfinite(depth[sd.y0:sd.y1]).mean())
            rects.put(rect)                                   # NPU works on this frame while we do the maths below
            zones = analyse_zones(depth, geo)
            S.depth = depth
            if S.level_req:                                   # self-levelling requested from the web UI
                S.level_req = False
                m = fit_ground(depth, sd)
                if m and m["inlier_frac"] >= 0.35 and abs(m["roll_deg"]) < 8 and 0.6 < m["height_m"] < 2.2 and -5 < m["pitch_deg"] < 45:
                    S.mount = m; save_mount(m); geo.set(m["height_m"], m["pitch_deg"])
                    say(f"Levelled. Camera tilt {m['pitch_deg']:.0f} degrees, height {m['height_m']:.1f} meters", 2); log(f"levelled: {m}")
                else:
                    S.level_result = m; say("Levelling failed. Stand on a clear flat floor with texture", 2); log(f"level failed: {m}")
            floor = analyse_floor(depth, geo) if S.mount else None
            objects = []
            for o in shared["dets"]:                          # latest NPU result (at most one frame old)
                o = dict(o); x1, y1, x2, y2 = o["box"]
                o["dist"] = object_distance(depth, o["box"]); o["bearing"] = bearing((x1 + x2) / 2, sd)
                objects.append(o)
            if S.cam_bad < 2:                                      # a covered lens gives junk depth: say 'vision lost', not hazards
                for pri, key, text in policy.update(zones, objects, time.time(), floor):
                    say(text, pri, key)
            S.last_ok = time.time(); n += 1
            if n % 10 == 0: S.fps = 10 / (time.time() - t0); t0 = time.time()
            jpg = None
            if S.viewers > 0:                                 # only draw/encode the debug view when someone watches
                jpg = cv2.imencode(".jpg", annotate(rect, depth, objects, zones), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            with S.lock:
                S.jpeg = jpg
                S.status = {"fps": round(S.fps, 1), "zones": zones, "vision": S.vision, "valid_frac": round(S.valid_frac, 2), "temp_c": S.temp, "floor": ({k: (None if v is None else (list(map(lambda x: round(float(x), 2), v)) if isinstance(v, tuple) else v)) for k, v in floor.items()} if floor else "not levelled"), "mount": S.mount, "npu": S.npu_ok, "viewers": S.viewers,
                            "objects": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in o.items() if k != "box"} for o in objects],
                            "spoken": list(speaker.history)[-5:]}
    finally:
        RUN = False; time.sleep(0.3)
        for c in cams.values(): c.stop()
        if det: det.close()


def sysay(text):
    log(f"[system] {text}")
    if not QUIET: SPEAKER.say(text, 0)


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
                lost, last_lost = True, now; sysay("Vision lost. Use caution")
        elif lost:
            ok_since = ok_since or now
            if now - ok_since > 0.5: lost = False; sysay("Vision restored")
        if not lost:                                          # depth quality (valid-pixel fraction, guide 13.1 #2)
            if S.valid_frac < 0.04:
                deg_since = deg_since or now
                if now - deg_since > 2.0 and not degraded: degraded = True; sysay("Depth unreliable. Use caution")
            else:
                deg_since = None
                if degraded: degraded = False; sysay("Depth restored")
        if now - t_chk > 5:                                   # thermal / power / speed (guide 13.1 #8)
            t_chk = now; S.temp = round(read_temp(), 1)
            if (S.temp >= 80 or undervolt()) and now - last_heat > 60:
                last_heat = now; sysay("Warning. System hot or low power. Performance may drop" if S.temp >= 80 else "Warning. Low power supply")
            if 0 < S.fps < 4 and now - last_slow > 60:
                last_slow = now; sysay("Warning. Processing is slow")


PAGE = b"""<!doctype html><meta name=viewport content="width=device-width,initial-scale=1"><title>Navigation</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:1em}img{width:100%;max-width:900px}pre{background:#222;padding:.6em}</style>
<h2>Navigation helper &mdash; live view</h2><img src=/stream><pre id=s></pre>
<script>async function t(){try{s.textContent=JSON.stringify(await (await fetch('/status')).json(),null,1)}catch(e){}setTimeout(t,1000)}t()</script>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        try:
            if self.path == "/status":
                with S.lock: b = json.dumps(dict(S.status, stalled=time.time() - S.last_ok > 3)).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            elif DEBUG and self.path.startswith("/debug/blind"):
                S.force_blind = time.time() + 3.0; log("DEBUG: fake covered lens for 3 s")
                self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
            elif self.path == "/level":
                S.level_req = True
                b = b"Levelling requested - stand on flat clear floor, hold still. Result is spoken; see /status (mount)."
                self.send_response(200); self.send_header("Content-Type", "text/plain"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            elif self.path == "/stream":
                self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=F"); self.end_headers()
                last = None
                S.viewers += 1
                try:
                    while RUN:
                        with S.lock: j = S.jpeg
                        if j is not None and j is not last:
                            self.wfile.write(b"--F\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n"); last = j
                        time.sleep(0.05)
                finally:
                    S.viewers -= 1
            else:
                self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(PAGE)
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
    log(f"debug UI on http://0.0.0.0:{PORT}")
    try:
        pipeline()
    finally:
        log("shutdown complete")
        os._exit(0)   # skip interpreter teardown (hailort/picamera2 can crash during it and wedge the NPU)
