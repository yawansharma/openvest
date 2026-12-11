#!/usr/bin/env python3
"""Dual-camera MJPEG web server (stdlib + picamera2, no extra deps).
  /                -> page with both live views
  /stream/<0|1>    -> MJPEG stream
  /snapshot/<0|1>  -> latest frame as JPEG
  /health          -> JSON status
Env: PORT (8080), WIDTH (1640), HEIGHT (1232), FPS (15), QUALITY (80), CAMERAS ("0,1"), ROTATE (180)
"""
import io, os, sys, json, time, threading
import numpy as np, cv2
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from picamera2 import Picamera2
from libcamera import Transform
from picamera2.encoders import MJPEGEncoder, Quality
from picamera2.outputs import FileOutput

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'calibration'))
import config as C
CALDIR = os.path.join(ROOT, C.DATA_DIR)
os.makedirs(CALDIR, exist_ok=True)
cap_lock = threading.Lock()
PORT = int(os.environ.get("PORT", 8080))
W, H = int(os.environ.get("WIDTH", 1640)), int(os.environ.get("HEIGHT", 1232))
FPS = int(os.environ.get("FPS", 15))
ROTATE = int(os.environ.get("ROTATE", 180))  # 0 or 180 (sensor flips)
TRANSFORM = Transform(hflip=ROTATE == 180, vflip=ROTATE == 180)
CAMS = [int(c) for c in os.environ.get("CAMERAS", "0,1").split(",")]


class FrameBuffer(io.BufferedIOBase):
    def __init__(self):
        self.frame, self.count = None, 0
        self.cond = threading.Condition()

    def write(self, buf):
        with self.cond:
            self.frame, self.count = bytes(buf), self.count + 1
            self.cond.notify_all()
        return len(buf)

    def wait(self, last):
        with self.cond:
            self.cond.wait_for(lambda: self.count != last, timeout=5)
            return self.frame, self.count


buffers, cams = {}, {}
for idx in CAMS:
    cam = Picamera2(idx)
    cfg = cam.create_video_configuration(main={"size": (W, H)}, controls={"FrameRate": FPS}, transform=TRANSFORM)
    cam.configure(cfg)
    buffers[idx] = FrameBuffer()
    cam.start_recording(MJPEGEncoder(), FileOutput(buffers[idx]), quality=Quality.HIGH)
    cams[idx] = cam

PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Navigation cameras</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:1em}
.row{display:flex;flex-wrap:wrap;gap:1em}figure{margin:0;flex:1 1 45%%}
img{width:100%%;background:#000}a{color:#8cf}</style>
<h2>Navigation cameras (%dx%d @ %d fps)</h2><div class=row>%s</div>"""
FIG = '<figure><img src="/stream/%d"><figcaption>Camera %d &middot; <a href="/snapshot/%d">snapshot</a></figcaption></figure>'


def to_gray(arr):
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)  # XBGR8888 -> [R,G,B,X] in numpy


def pair_index():
    n = [int(f[4:8]) for f in os.listdir(CALDIR) if f.startswith("left") and f.endswith(".png")]
    return max(n, default=-1) + 1


def quick_check():
    out = {}
    for name, idx in (("left", C.LEFT_CAM), ("right", C.RIGHT_CAM)):
        frame = buffers[idx].frame
        g = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_GRAYSCALE) if frame else None
        if g is None: out[name] = False; continue
        g = cv2.resize(g, None, fx=0.5, fy=0.5)
        out[name] = bool(cv2.findChessboardCorners(
            g, C.PATTERN, cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_ADAPTIVE_THRESH)[0])
    return out


def capture_pair():
    with cap_lock:
        arrs = {}
        for name, idx in (("left", C.LEFT_CAM), ("right", C.RIGHT_CAM)):
            arrs[name] = cams[idx].capture_array("main")
        found = {}
        for name, a in arrs.items():
            ok, _ = cv2.findChessboardCornersSB(to_gray(a), C.PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
            found[name] = bool(ok)
        if not all(found.values()):
            return {"saved": False, "found": found, "count": pair_index()}
        i = pair_index()
        for name, a in arrs.items():
            cv2.imwrite(os.path.join(CALDIR, f"{name}{i:04d}.png"), cv2.cvtColor(a, cv2.COLOR_RGBA2BGR))
        return {"saved": True, "found": found, "count": i + 1}


CAL_PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Stereo calibration</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:1em}
.row{display:flex;gap:1em}figure{margin:0;flex:1}img{width:100%%;background:#000;border:6px solid #a33;box-sizing:border-box}
img.ok{border-color:#3a3}button{font-size:1.4em;padding:.6em 1.2em}#msg{margin:.6em 0;font-size:1.2em}</style>
<h2>Stereo calibration &mdash; board %dx%d inner corners, %s mm squares</h2>
<div class=row><figure><img id=l src="/stream/%d"><figcaption>LEFT (cam %d)</figcaption></figure>
<figure><img id=r src="/stream/%d"><figcaption>RIGHT (cam %d)</figcaption></figure></div>
<p><button onclick=cap()>Capture pair</button> <button onclick=cap(true)>Auto (every 2 s while both green)</button></p>
<div id=msg>Pairs saved: <b id=n>%d</b></div>
<script>
let auto=false;
async function chk(){try{let j=await (await fetch('/api/check')).json();
 l.className=j.left?'ok':'';r.className=j.right?'ok':'';
 if(auto&&j.left&&j.right&&!busy)cap();}catch(e){} setTimeout(chk,700)}
let busy=false;
async function cap(a){if(a===true)auto=!auto;if(a===true)return; if(busy)return;busy=true;
 let j=await (await fetch('/api/capture',{method:'POST'})).json();
 n.textContent=j.count;
 msg.firstChild.textContent=j.saved?'Saved! Pairs saved: ':'NOT saved (board not found in '+(j.found.left?'':'left ')+(j.found.right?'':'right')+'). Pairs saved: ';
 await new Promise(r=>setTimeout(r,2000));busy=false}
chk();
</script>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == "/api/capture":
            return self._send(200, "application/json", json.dumps(capture_pair()).encode())
        self._send(404, "text/plain", b"not found")

    def do_GET(self):
        parts = self.path.split("?")[0].strip("/").split("/")
        try:
            if parts == [""]:
                body = PAGE % (W, H, FPS, "".join(FIG % (i, i, i) for i in CAMS))
                return self._send(200, "text/html", body.encode())
            if parts == ["calibrate"]:
                body = CAL_PAGE % (C.PATTERN[0], C.PATTERN[1], C.SQUARE_MM, C.LEFT_CAM, C.LEFT_CAM, C.RIGHT_CAM, C.RIGHT_CAM, pair_index())
                return self._send(200, "text/html", body.encode())
            if parts == ["api", "check"]:
                return self._send(200, "application/json", json.dumps(quick_check()).encode())
            if parts == ["health"]:
                return self._send(200, "application/json", json.dumps(
                    {"cameras": CAMS, "frames": {i: buffers[i].count for i in CAMS}}).encode())
            if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) in buffers:
                buf = buffers[int(parts[1])]
                if parts[0] == "snapshot":
                    frame, _ = buf.wait(-1)
                    return self._send(200, "image/jpeg", frame)
                if parts[0] == "stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    last = -1
                    while True:
                        frame, last = buf.wait(last)
                        if frame is None: continue
                        self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(frame))
                        self.wfile.write(frame + b"\r\n")
            self._send(404, "text/plain", b"not found")
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    print(f"Serving cameras {CAMS} on http://0.0.0.0:{PORT}", flush=True)
    try:
        ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
    finally:
        for c in cams.values(): c.stop_recording()
