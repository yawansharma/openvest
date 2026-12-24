#!/usr/bin/env python3
"""Navigation helper main service: stereo cameras -> depth + NPU detection -> hazards -> speech.
Evaluation dashboard on :8080 (see nav/dashboard.py). Owns the cameras (stop camera-server first; systemd unit has Conflicts=)."""
import os, re, sys, json, time, math, threading, signal, collections
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from picamera2 import Picamera2
from libcamera import Transform
from nav.depth import StereoDepth
from nav.depthfix import FixedStereoDepth
from nav.hazards import Geometry, analyse_zones, analyse_cues, floor_cues, obstacle_regions, unlevelled_filter, thresholds, WEDGE, centre_band, object_distance, bearing
from nav.arbiter import Arbiter, Steer, Gate
from nav.floor import analyse_floor, fit_ground, load_mount, save_mount
from nav.speech import Speaker
from nav.stairs import StairDetector
from nav.quality import BlurGate
from nav.dashboard import PAGE
from nav.calibpage import Calib, PAGE as CAL_PAGE
from nav import review, neuralgate
NEURAL_GATE = os.environ.get('NEURAL_GATE', '1') == '1'
from nav.recorder import Recorder, PAGE as REC_PAGE, list_walks, walk_info, frame_path, delete_walk

LEFT, RIGHT = int(os.environ.get("CAM_LEFT", 1)), int(os.environ.get("CAM_RIGHT", 0))   # camera indices (calibration/config.py); swapped when the rig was remounted upright
SIZE = (656, 492)
PORT = int(os.environ.get("PORT", 8080))
FPS = int(os.environ.get("FPS", 20))
EXPO_CAPS_MS = [float(x) for x in os.environ.get("EXPO_CAPS_MS", "16,8").split(",")]; EXPO_CAP_START = int(os.environ.get("EXPO_CAP", "0"))   # exposure cap (blur fix): longest shutter time the auto-exposure may use (level 1, level 2); the camera raises gain instead. EXPO_CAP=0 off / 1 / 2 at start
USE_NPU = os.environ.get("USE_NPU", "1") == "1"
QUIET = os.environ.get("QUIET", "0") == "1"          # log instead of speaking
DEBUG = os.environ.get("ENABLE_DEBUG", "0") == "1"   # test hooks (fake covered lens); OFF in the service
FLIP = os.environ.get("CAM_FLIP", "1") == "1"      # 1 = 180 deg (matches the saved stereo calibration); 0 = no flip
RENDER_MIN_S = 0.33
STREAMS = ("overlay", "depth", "left", "right", "raw", "neural")


def log(msg):
    print(time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}", msg, flush=True)


class State:
    def __init__(self):
        self.lock = threading.Lock(); self.ng_cut = 0      # stereo objects removed by the neural check on the latest frame (fusion mode)
        self.status, self.jpegs = {}, {k: None for k in STREAMS}
        self.viewers = {k: 0 for k in STREAMS}; self.snap = {k: 0.0 for k in STREAMS}
        self.last_ok, self.fps, self.npu_ok = 0.0, 0.0, False
        self.depth, self.level_req, self.mount, self.geo = None, False, None, None
        self.cam_bad, self.valid_frac, self.temp, self.vision, self.force_blind = 0, 1.0, 0.0, "ok", 0.0
        self.events, self.ev_id, self.mute = collections.deque(maxlen=300), 0, False
        self.timing, self.latency_ms, self.t_npu = {}, 0.0, 0.0
        self.surface_warn, self.t_render = False, 0.0
        self.raw_pair = None; self.pair_gap_ms = None
        self.expo = None; self.expo_cap = 0; self.expo_avail = False; self.cams = {}      # expo = last (left exposure us, left gain, right exposure us, right gain)
        self.stairs, self.stairs_alert = {"enabled": False, "reason": "starting"}, None      # live staircase detector (nav/stairs.py): result dict + a pending spoken alert
        self.verbosity, self.cues, self.sys_lost, self.sys_deg = int(os.environ.get('SPEECH_LEVEL', 0)), [], False, False


S = State()
CAL = Calib()
REC = Recorder(meta_fn=lambda: {"wedge": dict(WEDGE), "mount": S.mount, "size": list(SIZE), "thresholds": thresholds(), "depth_mode": getattr(getattr(S, "sd", None), "mode", "raw"), "raft": getattr(getattr(S, "sd", None), "raft_on", False), "dp2": getattr(getattr(S, "sd", None), "dp2_on", False), "dp2_model": getattr(getattr(getattr(S, "sd", None), "dp2", None), "label", None), "stereo_fix": getattr(getattr(S, "sd", None), "fix_on", False), "smoothing": getattr(getattr(S, "sd", None), "smooth_on", False), "expo_caps_ms": EXPO_CAPS_MS, "expo_cap_available": S.expo_avail})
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


def capped_tuning():
    """The stock imx219 tuning with two extra exposure profiles whose shutter stops at EXPO_CAPS_MS[0] ('short' slot, level 1) and EXPO_CAPS_MS[1] ('custom' slot, level 2); then gain rises 1 -> 10.
    The stock 'normal' profile lets the shutter reach 30 ms at gain 2 and 50 ms at gain 4, which smears a walking-speed picture.  Switching AeExposureMode at run time changes the cap."""
    try:
        t = json.load(open("/usr/share/libcamera/ipa/rpi/pisp/imx219.json"))
        for a in t["algorithms"]:
            if "rpi.agc" in a:
                for ch in a["rpi.agc"]["channels"]:
                    for slot, ms in (("short", EXPO_CAPS_MS[0]), ("custom", EXPO_CAPS_MS[1])): ch["exposure_modes"][slot] = {"shutter": [100, int(ms * 1000), int(ms * 1000)], "gain": [1.0, 1.0, 10.0]}
        return t
    except Exception as e: log(f"exposure cap unavailable (tuning file): {e}"); return None


EXPO_MODE = {0: 0, 1: 1, 2: 3}          # level -> libcamera AeExposureMode (0 normal, 1 short, 3 custom)


def expo_cap_ms(level=None): lv = S.expo_cap if level is None else level; return EXPO_CAPS_MS[lv - 1] if lv else 0.0


def set_expo_cap(level):
    level = int(level)
    for c in S.cams.values(): c.set_controls({"AeExposureMode": EXPO_MODE[level]})
    S.expo_cap = level


def open_cams():
    cams = {}; tun = capped_tuning(); S.expo_avail = tun is not None
    for name, idx in (("left", LEFT), ("right", RIGHT)):
        c = Picamera2(idx, tuning=tun) if tun else Picamera2(idx)
        c.configure(c.create_video_configuration(
            main={"size": (1640, 1232), "format": "YUV420"}, lores={"size": SIZE, "format": "RGB888"},
            controls={"FrameRate": FPS}, transform=Transform(hflip=FLIP, vflip=FLIP), buffer_count=4))
        c.start(); cams[name] = c
    S.cams = cams
    if tun and EXPO_CAP_START: set_expo_cap(EXPO_CAP_START)
    return cams


# ---------- evaluation renderings (only built when somebody is watching that stream) ----------
def put(img, text, x, y, color=(255, 255, 255), s=0.5):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, color, 1, cv2.LINE_AA)


def depth_color(depth):
    valid = depth > 0                                                    # NaN > 0 is False
    v8 = ((5.0 - np.where(valid, depth, 5.0)) * (255 / 4.6)).clip(0, 255).astype(np.uint8)
    col = cv2.applyColorMap(v8, cv2.COLORMAP_TURBO)
    col[~valid] = (24, 24, 24)
    return col


WEDGE_STYLE = {"mode": "ground", "show": False}   # lines on the camera panels are OFF by default (the red / blue-grey tint already shows what counts)        # "ground": edges lie ON the floor, emerging from the horizon | "planes": full-height vertical planes


def draw_wedge(img, geo, sd, label=True):
    """Draw the obstacle WEDGE through this camera.
    ground (default): the two radial edges and the range arc LIE ON THE FLOOR. Seen by a level camera each edge emerges from its vanishing point on the horizon
      (eye level, through the image centre) and runs toward the viewer along the ground; with the camera tilted down the whole wedge appears on the floor.
      Bright = inside the range limit (counts), dim = beyond it (ignored). Grey = flank sectors (silent context).
    planes: each azimuth limit as a full-height vertical plane (a straight line radiating from the point below the camera)."""
    if not WEDGE_STYLE["show"]: return img
    H, c, s = geo.cam_height, math.cos(geo.th), math.sin(geo.th)
    hd, R = WEDGE["half_deg"], WEDGE["range_m"]; fd, FR = hd + WEDGE["flank_deg"], WEDGE["flank_range_m"]
    h_img, w_img = img.shape[:2]; k0, k1 = (0 - sd.cy) / sd.f, (h_img - sd.cy) / sd.f

    def px(r, ang, h=0.0):
        F, X = r * math.cos(math.radians(ang)), r * math.sin(math.radians(ang))
        z, y = F * c + (H - h) * s, (H - h) * c - F * s
        return None if z < 0.15 else (sd.cx + sd.f * X / z, sd.cy + sd.f * y / z)

    def line(pts, col, th=1):
        pts = [q for q in pts if q is not None]
        if len(pts) > 1: cv2.polylines(img, [np.clip(np.array(pts), -4000, 4000).astype(np.int32)], False, col, th, cv2.LINE_AA)
    v_hor = sd.cy - sd.f * math.tan(geo.th)                                        # horizon row (eye level)
    if 0 <= v_hor < h_img:
        for x in range(0, w_img, 14): cv2.line(img, (x, int(v_hor)), (x + 6, int(v_hor)), (200, 200, 200), 1)
        put(img, "horizon (camera eye level)", w_img - 190, max(14, int(v_hor) - 4), (200, 200, 200), 0.4)
    cv2.drawMarker(img, (int(sd.cx), int(sd.cy)), (255, 255, 255), cv2.MARKER_CROSS, 14, 1)   # camera centre / optical axis
    if WEDGE["shape"] == "corridor":
        Wd, FW, FAR = WEDGE["half_width_m"], WEDGE["half_width_m"] + WEDGE["flank_width_m"], 14.0

        def gp(F, X, h=0.0):                                               # ground point (forward F, lateral X) -> pixel
            z, y = F * c + (H - h) * s, (H - h) * c - F * s
            return None if z < 0.15 else (sd.cx + sd.f * X / z, sd.cy + sd.f * y / z)
        Fs_in, Fs_far = np.geomspace(0.3, R, 24), np.geomspace(R, FAR, 40)
        for sx in (-1, 1):
            line([gp(F, sx * FW) for F in np.geomspace(0.3, WEDGE["flank_range_m"], 24)], (150, 150, 150), 1)       # flank rails (silent context)
            line([gp(F, sx * Wd) for F in Fs_far], (210, 210, 0), 2)                                              # rails beyond the limit: ignored
            line([gp(F, sx * Wd) for F in Fs_in], (255, 255, 0), 3)                                               # rails inside the limit: counted
        for F in np.arange(1.0, FAR, 1.0):                                                                      # sleepers every metre: gives the railway depth cue
            if F < R - 0.01 or F > R + 0.01: line([gp(F, -Wd), gp(F, Wd)], (110, 110, 0), 1)
        line([gp(R, -Wd), gp(R, Wd)], (0, 215, 255), 3)                                                         # the range limit: gold sleeper
        pm = gp(R, 0.0)
        if pm and 0 <= pm[1] < h_img: put(img, f"{R:.1f} m", int(np.clip(pm[0] - 18, 4, w_img - 60)), int(np.clip(pm[1] - 6, 14, h_img - 24)), (0, 215, 255), 0.45)
        if label:
            note = f"obstacle corridor: +/-{Wd:.2f} m wide, <= {R:.1f} m ahead"
            if pm is None or pm[1] >= h_img: note += "  | gold limit line is BELOW the frame: tilt camera down ~20 deg"
            if not S.mount: note += "  (not levelled: assumes level, 1.3 m high)"
            put(img, note, 8, h_img - 8, (255, 255, 0), 0.40)
        return img
    if WEDGE_STYLE["mode"] == "planes":
        def radial(deg, col, th):
            t = math.tan(math.radians(deg)); (u0, u1) = (int(np.clip(sd.cx + sd.f * t * (c - k * s), -4000, 4000)) for k in (k0, k1))
            cv2.line(img, (u0, 0), (u1, h_img), col, th, cv2.LINE_AA)
        for a in (-fd, fd): radial(a, (150, 150, 150), 1)
        for a in (-hd, hd): radial(a, (255, 255, 0), 2)
        for a in (-hd, hd): line([px(R, a, 0.0), px(R, a, 1.8)], (0, 215, 255), 1)
        line([px(R, a, 1.8) for a in np.linspace(-hd, hd, 12)], (0, 215, 255), 1)
    else:
        FAR = 12.0
        for a in (-fd, fd): line([px(r, a) for r in np.geomspace(0.3, FR, 20)], (150, 150, 150), 1)          # flank edges (context only)
        for a in (-hd, hd):
            line([px(r, a) for r in np.geomspace(R, FAR, 30)], (210, 210, 0), 2)                              # beyond the limit: still the same radial line, dim
            line([px(r, a) for r in np.geomspace(0.3, R, 20)], (255, 255, 0), 3)                              # inside the limit: counts as obstacle zone
    line([px(R, a) for a in np.linspace(-hd, hd, 24)], (0, 215, 255), 2)                                       # range arc on the floor
    if label:
        pe = px(R, hd) or px(R, 0)
        pm = px(R, 0)
        if pm and 0 <= pm[1] < h_img: put(img, f"{R:.1f} m", int(np.clip(pm[0] - 18, 4, w_img - 60)), int(np.clip(pm[1] - 6, 14, h_img - 24)), (0, 215, 255), 0.45)
        far = px(8.0, hd)
        if far and 0 <= far[1] < h_img: put(img, f"+{hd:.0f} deg", int(np.clip(far[0] - 20, 2, w_img - 70)), int(np.clip(far[1] - 6, 14, h_img - 6)), (255, 255, 0), 0.42)
        far = px(8.0, -hd)
        if far and 0 <= far[1] < h_img: put(img, f"-{hd:.0f} deg", int(np.clip(far[0] - 20, 2, w_img - 70)), int(np.clip(far[1] - 6, 14, h_img - 6)), (255, 255, 0), 0.42)
        note = f"obstacle wedge: +/-{hd:.0f} deg, <= {R:.1f} m"
        if WEDGE_STYLE["mode"] == "ground" and (pm is None or pm[1] >= h_img): note += "  | floor within limit is BELOW the frame: tilt camera down ~20 deg"
        if not S.mount: note += "  (not levelled: assumes level, 1.3 m high)"
        put(img, note, 8, h_img - 8, (255, 255, 0), 0.40)
    return img


def render_depth(depth, sd, geo, col=None):
    v = (depth_color(depth) if col is None else col).copy()
    for y in (sd.y0, sd.y1 - 1): cv2.line(v, (0, y), (v.shape[1], y), (255, 255, 255), 1)
    for i, m in enumerate((0.5, 1, 2, 3, 5)):                      # colour key
        c = depth_color(np.full((1, 1), m, np.float32))[0, 0].tolist(); x = 8 + i * 52
        cv2.rectangle(v, (x, 6), (x + 14, 20), c, -1); put(v, f"{m}m", x + 17, 18, s=0.4)
    return draw_wedge(v, geo, sd)


def render_raw(dbg, sd, geo):
    """Stereo only (before fusion), same colours as the main depth map."""
    if dbg is None: return note_panel(sd, "RAW STEREO: shown while Depth = FUSION")
    d = np.full(sd.size[::-1], np.nan, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"): d[sd.y0:sd.y1] = sd.f * sd.B / dbg[0]
    v = depth_color(d); put(v, "RAW STEREO (before fusion)", 8, 40, (255, 255, 255), 0.5); return v


def render_neural(dbg, sd, geo):
    """The neural net's own output: RELATIVE depth, scaled per frame for display only (warm = near)."""
    if dbg is None: return note_panel(sd, "NEURAL DEPTH: shown while Depth = FUSION")
    r = cv2.resize(dbg[1].astype(np.float32), sd.size); lo, hi = np.percentile(r, [2, 98])
    v = cv2.applyColorMap((np.clip((r - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    put(v, "NEURAL (relative depth, no metric scale)", 8, 40, (255, 255, 255), 0.5); return v


def note_panel(sd, text):
    v = np.full((sd.size[1], sd.size[0], 3), 24, np.uint8); put(v, text, 12, sd.size[1] // 2, (200, 200, 200), 0.55); return v


def render_overlay(rect, depth, objects, zones, geo, sd, floor, proj=None, col=None):
    col = depth_color(depth) if col is None else col
    has = (depth > 0)[..., None]
    vis = np.where(has, cv2.addWeighted(rect, 0.62, col, 0.38, 0), rect)
    m, ign = obstacle_regions(depth, geo, proj)
    for mask, bgr, a in ((ign, (170, 120, 60), 0.4), (m, (60, 60, 255), 0.55)):      # blue-grey = solid but OUTSIDE the wedge / too far: ignored; red = counted
        tint = cv2.addWeighted(vis, 1 - a, np.full_like(vis, bgr), a, 0)
        np.copyto(vis, tint, where=mask[..., None])
    for o in objects:
        x1, y1, x2, y2 = o["box"]; cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        put(vis, f"{o['label']} {o['dist']:.1f}m" if o.get("dist") else f"{o['label']} (no depth)", x1 + 3, max(14, y1 + 14), s=0.45)
    zt = "  ".join(f"{k}:{'clear' if v is None else f'{v:.1f}m'}" for k, v in zones.items())
    put(vis, zt, 8, 18, (0, 255, 255), 0.55)
    draw_wedge(vis, geo, sd)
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


def grab(cam):
    """one low-res frame AND its sensor timestamp (ns), from the same request (capture_array drops the metadata)"""
    rq = cam.capture_request()
    try: m = rq.get_metadata(); return rq.make_array("lores"), m.get("SensorTimestamp"), (m.get("ExposureTime"), m.get("AnalogueGain"))
    finally: rq.release()


def capture_loop(cams, box):
    while RUN:
        try:
            l, tl, el = grab(cams["left"]); r, tr, er = grab(cams["right"]); S.raw_pair = (l, r); S.expo = (el[0], el[1], er[0], er[1]); S.pair_gap_ms = (tr - tl) / 1e6 if (tl and tr) else None; box.put((l, r, time.time()))
            if CAL.want.is_set():                                   # calibration page asked for a full-resolution pair (static board)
                CAL.want.clear()
                try: CAL.res = tuple(cams[k].capture_array("main")[:1232, :1640].copy() for k in ("left", "right"))
                except Exception as e: log(f"calib grab failed: {e}"); CAL.res = None
                CAL.done.set()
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


def stairs_loop(det, box):
    """Staircase detector in its OWN thread (about 0.13 s a frame): the main loop only drops (rect, depth) into the mailbox, never waits.  The spoken alert is handed back through S.stairs_alert and said by the main loop (one thread talks to the audio helper)."""
    ver = 0
    while RUN:
        item, ver = box.get(ver)
        if item is None: continue
        try: r = det.update(item[0], item[1])
        except Exception as e:
            log(f"stairs detector error: {type(e).__name__}: {e}"); S.stairs = {"enabled": False, "reason": f"error: {e}"}; return
        r["enabled"] = True; S.stairs = r
        if r["alert"]: S.stairs_alert = r["alert"]; emit("info", f"STAIRS: {r['alert']} (probability {r['p']:.2f}, up-probability {r['p_up']:.2f})", None, str(r))


def render_loop(box, sd, geo):
    """Builds the evaluation video panels from the latest decision data, off the safety loop."""
    ver, last = 0, 0.0
    try: os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)     # lowest priority: never steal CPU from depth/NPU
    except Exception: pass
    while RUN:
        item, ver = box.get(ver)
        if item is None: continue
        rect, rect_r, depth, objects, zones, floor, proj, views, dbg = item
        if time.time() - last < RENDER_MIN_S: continue                       # panels refresh ~3x/s; decisions still run on every frame
        last = time.time()
        try:
            t = time.perf_counter(); out = {}
            col = depth_color(depth) if ("overlay" in views or "depth" in views) else None      # colour the depth ONCE for both panels
            if "overlay" in views: out["overlay"] = enc(render_overlay(rect, depth, objects, zones, geo, sd, floor, proj, col))
            if "depth" in views: out["depth"] = enc(render_depth(depth, sd, geo, col))
            if "raw" in views: out["raw"] = enc(render_raw(dbg, sd, geo))
            if "neural" in views: out["neural"] = enc(render_neural(dbg, sd, geo))
            if "left" in views: out["left"] = enc(draw_wedge(rect.copy(), geo, sd))
            if "right" in views: out["right"] = enc(draw_wedge(rect_r.copy(), geo, sd))
            S.t_render = (time.perf_counter() - t) * 1000
            with S.lock:
                for k in STREAMS: S.jpegs[k] = out.get(k)
        except Exception as e: log(f"render error: {e}")


def headline(cues, floor, vision):
    if vision != "ok": return {"level": "lost", "text": "VISION LOST"}
    if not cues: return {"level": "clear", "text": "CLEAR - silent"}
    g = [c for c in cues if c["kind"] in ("steer", "stop")]
    if g:
        c = g[0]
        if c["kind"] == "stop": return {"level": "stop", "text": "STOP - no free side"}
        return {"level": "stop" if c["alarm"] else "caution", "text": f"MOVE {'LEFT' if c['az'] < 0 else 'RIGHT'} - obstacle ahead {c['dist']:.1f} m"}
    c = max(cues, key=lambda c: (c["alarm"], c["urg"])); side = "left" if c["az"] < -centre_band() else "right" if c["az"] > centre_band() else "ahead"
    return {"level": "stop" if c["alarm"] else "caution", "text": f"{c['kind'].upper()} {side} {c['dist']:.1f} m"}


def jf(v):
    if v is None: return None
    if isinstance(v, (tuple, list)): return [round(float(x), 2) for x in v]
    if isinstance(v, (np.floating, float)): return None if v != v else round(float(v), 2)
    return v


def pipeline():
    global RUN
    sd = FixedStereoDepth(size=SIZE, rows=(0.12, 1.0), fix=os.environ.get("STEREO_FIX", "0") == "1", smooth=os.environ.get("STEREO_SMOOTH", "0") == "1")      # include the lower rows: that is where the floor is. Both upgrades default OFF (raw = validated path)
    geo, arb, steer, gate = Geometry(sd), Arbiter(emit), Steer(), Gate()
    S.geo, S.mount = geo, load_mount()
    if S.mount: geo.set(S.mount["height_m"], S.mount["pitch_deg"]); log(f"mount loaded: {S.mount}")
    else: log("camera not levelled: floor alerts OFF. Stand on a flat, clear floor and open /level")
    det, npu_dev, rel, raft, dp2 = None, None, None, None, None
    if USE_NPU:
        try:
            from nav.detector import Detector
            from hailo_platform import VDevice, HailoSchedulingAlgorithm
            vp = VDevice.create_params(); vp.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN    # several nets share the chip
            npu_dev = VDevice(vp)
            det = Detector(target=npu_dev); S.npu_ok = True; log("NPU detector ready")
        except Exception as e:
            log(f"NPU unavailable: {e}"); say("Object recognition unavailable", 2)
        if det is not None:
            try:
                from nav.reldepth import RelDepth
                rel = RelDepth(target=npu_dev); sd.relnet = rel; log("NPU relative-depth net ready (fusion option available)")
            except Exception as e:
                log(f"relative-depth net unavailable, fusion option disabled: {e}")
            try:                                            # RAFT-Stereo on the same chip: the "RAFT on Hailo" button (off until pressed)
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "hailo_raft"))
                from pi_raft import HailoRaft
                raft = HailoRaft(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "raft_v2"), iters=7, vd=npu_dev)
                raft.disparity(np.zeros((448, 672, 3), np.uint8), np.zeros((448, 672, 3), np.uint8)); sd.raft = raft; log("RAFT-Stereo on the NPU ready (RAFT button available)")
                if os.environ.get("RAFT_START", "0") == "1": sd.raft_want = True; log("RAFT-Stereo on the NPU is the depth source from start (RAFT_START=1)")
            except Exception as e:
                log(f"RAFT on the NPU unavailable, button disabled: {e}"); raft = None
            try:                                            # Depth Pro 2 (one camera, metric) on the same chip: the "Depth Pro 2 on Hailo" button (off until pressed)
                from nav.depthpro import DepthPro2
                dp2 = DepthPro2(npu_dev); dp2.inverse(np.random.default_rng(0).integers(0, 255, (SIZE[1], SIZE[0], 3), np.uint8)); sd.dp2 = dp2; log(f"Depth Pro 2 on the NPU ready ({dp2.label}; button available, experimental)")
            except Exception as e:
                log(f"Depth Pro 2 on the NPU unavailable, button disabled: {e}"); dp2 = None
    if os.environ.get("DP2_START", "0") == "1":             # start on Depth Pro 2; its button's OFF goes back to what would have been on otherwise (RAFT with RAFT_START=1)
        if dp2 is not None: sd.raft_before = sd.raft_want; sd.dp2_want = True; sd.raft_want = False; log(f"Depth Pro 2 ({dp2.label}) is the depth source from start (DP2_START=1)")
        else: say(f"Depth Pro 2 unavailable, using {'RAFT' if sd.raft_want else 'stereo matching'}", 2)          # never a silent change of depth source
    sd.set_mode(os.environ.get("DEPTH_MODE", "raw")); S.depth_mode = sd.mode; S.sd = sd
    cams = open_cams()
    log(f"cameras up; depth min range {sd.min_depth:.2f} m")
    say("Navigation ready", 3)
    frames, rects, shared = Latest(), Latest(), {"dets": []}
    renders = Latest()
    threads = [threading.Thread(target=capture_loop, args=(cams, frames), daemon=True), threading.Thread(target=render_loop, args=(renders, sd, geo), daemon=True)]
    if det is not None: threads.append(threading.Thread(target=detect_loop, args=(det, rects, shared), daemon=True))
    stairs, stair_box = None, Latest()
    try: stairs = StairDetector(sd); threads.append(threading.Thread(target=stairs_loop, args=(stairs, stair_box), daemon=True)); log("staircase detector ready")
    except Exception as e: log(f"staircase detector disabled: {e}"); S.stairs = {"enabled": False, "reason": str(e)}
    for t in threads: t.start()
    n, t0, ver, thr, was_bad = 0, time.time(), 0, thresholds(), False
    last_cues_ev = 0
    lvl_hist, frame_i = [], 0
    blur = BlurGate(); BLUR_ON = os.environ.get('BLUR_GATE', '1') == '1'
    try:
        while RUN:
            tw = time.perf_counter(); pair, ver = frames.get(ver)
            if pair is None: continue
            lf, rf, ts = pair; T = {"capture_wait": (time.perf_counter() - tw) * 1000}
            bad = any((lambda g: g.mean() < 10 or g.std() < 5)(f[::4, ::4]) for f in (lf, rf)) or time.time() < S.force_blind   # covered / dead / black lens
            S.cam_bad = S.cam_bad + 1 if bad else 0
            t = time.perf_counter(); depth, rect = sd.compute(lf, rf); T["depth"] = (time.perf_counter() - t) * 1000
            S.valid_frac = float(np.isfinite(depth[sd.y0:sd.y1:2, ::2]).mean())
            rects.put(rect)                                   # NPU works on this frame while we do the maths below
            t = time.perf_counter(); proj = geo.project(depth); zones = analyse_zones(depth, geo, proj); T["zones"] = (time.perf_counter() - t) * 1000
            S.depth = depth
            frame_i += 1
            if stairs is not None:                            # the staircase model was trained on RAFT depth, so it only runs when RAFT is the depth source
                if sd.raft_on and S.cam_bad < 2: stair_box.put((rect, depth))
                else: S.stairs = {"enabled": False, "reason": "camera covered" if sd.raft_on else "needs RAFT depth (RAFT is off)"}; stairs.reset()
            if S.level_req:                                   # self-levelling requested from the web UI
                S.level_req = False
                m = fit_ground(depth, sd)
                if m and m["inlier_frac"] >= 0.35 and abs(m["roll_deg"]) < 8 and 0.6 < m["height_m"] < 2.2 and -5 < m["pitch_deg"] < 45:
                    S.mount = m; save_mount(m); geo.set(m["height_m"], m["pitch_deg"])
                    say(f"Levelled. Camera tilt {m['pitch_deg']:.0f} degrees, height {m['height_m']:.1f} meters", 2, ctx=str(m)); log(f"levelled: {m}")
                else:
                    say("Levelling failed. Stand on a clear flat floor with texture", 2, ctx=str(m)); log(f"level failed: {m}")
            if not S.mount and frame_i % 6 == 0:                 # AUTO-LEVEL: until levelled the floor can look like a wall of obstacles
                m = fit_ground(depth, sd)
                ok_fit = m and m["inlier_frac"] >= 0.35 and abs(m["roll_deg"]) < 8 and 0.6 < m["height_m"] < 2.2 and 3 < m["pitch_deg"] < 45
                lvl_hist = (lvl_hist + [m])[-6:] if ok_fit else []
                if len(lvl_hist) == 6 and np.std([x["pitch_deg"] for x in lvl_hist]) < 1.5 and np.std([x["height_m"] for x in lvl_hist]) < 0.06:
                    m = {k: round(float(np.median([x[k] for x in lvl_hist])), 3) for k in ("height_m", "pitch_deg", "roll_deg", "inlier_frac")}
                    S.mount = m; geo.set(m["height_m"], m["pitch_deg"]); lvl_hist = []         # in memory only; re-done at every start
                    emit("info", f"AUTO-LEVELLED from the floor: camera tilt {m['pitch_deg']:.0f} deg, height {m['height_m']:.2f} m", None, str(m)); log(f"auto-levelled: {m}")
            t = time.perf_counter(); floor = analyse_floor(depth, geo, proj=proj) if S.mount else None; T["floor"] = (time.perf_counter() - t) * 1000
            objects = []
            for o in shared["dets"]:                          # latest NPU result (at most one frame old)
                o = dict(o); x1, y1, x2, y2 = o["box"]
                o["dist"] = object_distance(depth, o["box"]); o["bearing"] = bearing((x1 + x2) / 2, sd)
                objects.append(o)
            t = time.perf_counter()
            raw = []; blurred, sharp = blur.update(lf); blurred = blurred and BLUR_ON; S.blurred, S.sharp = blurred, sharp
            if S.cam_bad < 2 and not blurred:                                      # a covered lens gives junk depth: sound the SYSTEM cue, not hazards
                if was_bad: emit("info", "hazard sounds resumed"); was_bad = False
                ng_dbg = [] if (NEURAL_GATE and sd.mode == "fusion" and sd.dbg) else None
                raw = analyse_cues(depth, geo, proj, ng_dbg) + floor_cues(floor)
                if ng_dbg is not None:                                           # fusion mode: stereo objects must also be near according to the neural net
                    raw, ng_cut = neuralgate.gate(raw, ng_dbg, sd.dbg[1]); S.ng_cut = ng_cut
                if not S.mount:                                                   # not levelled: geometry is unreliable
                    raw, plane, (big, r2) = unlevelled_filter(raw, depth, geo, proj)
                    if plane and not S.surface_warn: emit("info", f"view dominated by a floor/ceiling-like plane ({big*100:.0f}% of image, r2 {r2:.2f}) and not levelled: hazard sounds held back")
                    S.surface_warn = plane
            elif S.cam_bad >= 2 and not was_bad:
                was_bad = True; emit("info", "hazard sounds SUPPRESSED: lens covered / no image")
            audio, speech, S.cues = arb.update(gate.filter(raw) + steer.decide(raw), time.time(), S.verbosity)
            if not QUIET and not S.mute: SPEAKER.set_cues(audio)      # spatial hazard sounds (guide ch.9)
            for pri, text, key in speech: say(text, pri, key, ctx="sparse hazard speech (level 1)")
            if S.stairs_alert: a, S.stairs_alert = S.stairs_alert, None; say(a, 2, "stairs", ctx="staircase detector (nav/stairs.py)")
            if REC.state == "recording":                                  # cheap: queue put only; encoding/disk happen in the writer thread
                REC.add(lf, rf, ts, {"raw": raw, "audio": audio, "speech": speech, "cues": S.cues, "zones": {k: jf(v) for k, v in zones.items()},
                                     "floor": ({k: jf(v) for k, v in floor.items()} if floor else None), "fps": round(S.fps, 1), "cam_bad": S.cam_bad,
                                     "stairs": S.stairs, "valid": round(S.valid_frac, 2), "stereo_fix": sd.fix_on, "smoothing": sd.smooth_on, "raft": sd.raft_on, "raft_available": sd.raft is not None, "raft_error": sd.raft_error, "raft_ms": round(sd.raft_ms), "dp2": sd.dp2_on, "dp2_available": sd.dp2 is not None, "dp2_error": sd.dp2_error, "dp2_ms": round(sd.dp2_ms), "dp2_model": sd.dp2.label if sd.dp2 else None, "shift_px": round(sd.shift_px, 1), "neg_frac": round(sd.neg_frac, 2), "pair_gap_ms": (None if S.pair_gap_ms is None else round(S.pair_gap_ms, 1)), "exp_us": (S.expo[0], S.expo[2]) if S.expo else None, "gain": ([round(S.expo[1], 2), round(S.expo[3], 2)] if S.expo and S.expo[1] else None), "expo_cap_ms": expo_cap_ms(), "wedge": dict(WEDGE), "levelled": bool(S.mount), "mute": S.mute or QUIET,
                                     "headline": headline(S.cues, floor, S.vision)["text"]})
            T["policy"] = (time.perf_counter() - t) * 1000
            S.last_ok = time.time(); n += 1; S.latency_ms = (S.last_ok - ts) * 1000
            if n % 10 == 0: S.fps = 10 / (time.time() - t0); t0 = time.time()
            views = {k for k in STREAMS if S.viewers[k] > 0 or time.time() - S.snap[k] < 2.0}  # only draw/encode what somebody is watching
            renders.put((rect, sd.rect_right, depth, objects, zones, floor, proj, views, sd.dbg))   # drawn in its OWN thread: a debugging page must not slow decisions
            T["render"] = 0.0; T["npu"] = S.t_npu; T["draw_thread"] = S.t_render
            vis = S.vision
            with S.lock:
                S.timing = {k: round(v, 1) for k, v in T.items()}
                S.status = {
                    "stairs": S.stairs, "fps": round(S.fps, 1), "latency_ms": round(S.latency_ms, 0), "vision": vis, "valid_frac": round(S.valid_frac, 2),
                    "temp_c": S.temp, "npu": S.npu_ok, "mute": S.mute or QUIET, "mount": S.mount, "timing_ms": S.timing, "thr": thresholds(),
                    "zones": {k: jf(v) for k, v in zones.items()}, "zones_raw": {k: jf(v) for k, v in zones.items()},
                    "floor": ({k: jf(v) for k, v in floor.items()} if floor else "not levelled"),
                    "objects": [{k: jf(v) for k, v in o.items() if k != "box"} for o in objects],
                    "headline": headline(S.cues, floor, vis), "cues": S.cues, "verbosity": S.verbosity,
                    "depth_mode": sd.mode, "stereo_fix": sd.fix_on, "smoothing": sd.smooth_on, "raft": sd.raft_on, "raft_available": sd.raft is not None, "raft_error": sd.raft_error, "raft_ms": round(sd.raft_ms), "dp2": sd.dp2_on, "dp2_available": sd.dp2 is not None, "dp2_error": sd.dp2_error, "dp2_ms": round(sd.dp2_ms), "dp2_model": sd.dp2.label if sd.dp2 else None, "shift_px": round(sd.shift_px, 1), "neg_frac": round(sd.neg_frac, 2), "fix_error": sd.fix_error, "smooth_available": sd.has_wls, "pair_gap_ms": (None if S.pair_gap_ms is None else round(S.pair_gap_ms, 1)), "expo_cap": S.expo_cap, "expo_avail": S.expo_avail, "expo_cap_ms": expo_cap_ms(), "expo_caps_ms": EXPO_CAPS_MS, "exp_ms": (round(S.expo[0] / 1000, 1) if S.expo and S.expo[0] else None), "gain": (round(S.expo[1], 1) if S.expo and S.expo[1] else None), "neural_check_removed": S.ng_cut, "fusion_available": sd.relnet is not None, "fusion_error": sd.fusion_error,
                    "fusion": ({k: round(float(v), 2) if not isinstance(v, bool) else v for k, v in sd.fusion.items()} if sd.fusion else None)}
    finally:
        RUN = False; time.sleep(0.3)
        for c in cams.values(): c.stop()
        if dp2: dp2.close()
        if raft: raft.close()
        if rel: rel.close()
        if det: det.close()
        if npu_dev is not None:
            try: npu_dev.release()
            except Exception: pass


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

    def _send_file_range(self, fp, ctype):
        size = os.path.getsize(fp); a, b = 0, size - 1; code = 200; rg = self.headers.get("Range", "")
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rg.strip()) if rg else None
        if m and (m.group(1) or m.group(2)):
            if m.group(1): a = int(m.group(1)); b = int(m.group(2)) if m.group(2) else size - 1
            else: a = max(0, size - int(m.group(2)))
            b = min(b, size - 1)
            if a > b: self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.send_header("Content-Length", "0"); self.end_headers(); return
            code = 206
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Accept-Ranges", "bytes"); self.send_header("Content-Length", str(b - a + 1))
        if code == 206: self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        with open(fp, "rb") as f:
            f.seek(a); left = b - a + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk: break
                self.wfile.write(chunk); left -= len(chunk)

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
            elif path.startswith("/snap/"):
                name = path.split("/")[2]
                if name not in STREAMS: return self._send(404, "text/plain", b"no such stream")
                S.snap[name] = time.time()                                    # tells the renderer somebody wants this panel
                j = S.jpegs[name]
                if j is None: return self._send(204, "text/plain", b"")
                self._send(200, "image/jpeg", j)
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
            elif path == "/depthmode":
                want = "fusion" if q.endswith("m=fusion") else "raw"
                sdx = getattr(S, "sd", None)
                if sdx is None: return self._send(503, "text/plain", b"not ready")
                sdx.fusion_error = None
                if want == "fusion" and sdx.relnet is None:
                    emit("info", "depth mode: fusion UNAVAILABLE (relative-depth net not loaded), staying on raw stereo"); return self._send(409, "text/plain", b"relative-depth net not loaded")
                sdx.want = want; emit("info", f"depth mode requested: {want}"); self._send(200, "text/plain", want.encode())
            elif path == "/raft":
                sdx = getattr(S, "sd", None); on = q.endswith("on=1")
                if sdx is None: return self._send(503, "text/plain", b"not ready")
                sdx.raft_error = None
                if on and sdx.raft is None:
                    emit("info", "RAFT on Hailo UNAVAILABLE (not loaded), staying on stereo matching"); return self._send(409, "text/plain", b"RAFT not loaded")
                if on: sdx.fix_want = sdx.smooth_want = False; sdx.want = "raw"; sdx.raft_want = True; sdx.dp2_want = False      # one depth source at a time (new one on before the old one off: no frame of plain stereo in between)
                sdx.raft_want = on; emit("info", f"RAFT on Hailo requested: {'ON (about 3 frames per second)' if on else 'OFF'}"); self._send(200, "text/plain", b"ok")
            elif path == "/dp2":
                sdx = getattr(S, "sd", None); on = q.endswith("on=1")
                if sdx is None: return self._send(503, "text/plain", b"not ready")
                sdx.dp2_error = None
                if on and sdx.dp2 is None:
                    emit("info", "Depth Pro 2 on Hailo UNAVAILABLE (not loaded), depth source unchanged"); return self._send(409, "text/plain", b"Depth Pro 2 not loaded")
                if on and not sdx.dp2_want: sdx.raft_before = sdx.raft_want; sdx.fix_want = sdx.smooth_want = False; sdx.want = "raw"; sdx.dp2_want = True; sdx.raft_want = False      # one depth source at a time
                elif not on and sdx.dp2_want: sdx.raft_want = getattr(sdx, "raft_before", False); sdx.dp2_want = False                    # OFF = back to what was on before
                emit("info", "Depth Pro 2 on Hailo requested: " + ("ON" if on else f"OFF, back to {'RAFT' if sdx.raft_want else 'stereo matching'}")); self._send(200, "text/plain", b"ok")
            elif path == "/expocap":
                lv = 1 if q.endswith("level=1") else 2 if (q.endswith("level=2") or q.endswith("on=1")) else 0
                if not S.expo_avail: emit("info", "exposure cap UNAVAILABLE (tuning file not loaded)"); return self._send(409, "text/plain", b"exposure cap unavailable")
                set_expo_cap(lv); emit("info", f"exposure cap {'ON: shutter at most %.0f ms, the camera raises gain instead (sharper, darker/noisier)' % expo_cap_ms(lv) if lv else 'OFF: normal auto-exposure'}"); self._send(200, "text/plain", b"ok")
            elif path in ("/stereofix", "/smooth"):
                sdx = getattr(S, "sd", None); on = q.endswith("on=1")
                if sdx is None: return self._send(503, "text/plain", b"not ready")
                sdx.fix_error = None
                if path == "/smooth" and on and not sdx.has_wls:
                    sdx.fix_error = "smoothing needs opencv-contrib (ximgproc)"; emit("info", "smoothing UNAVAILABLE (needs opencv-contrib), staying off"); return self._send(409, "text/plain", b"smoothing unavailable")
                if path == "/stereofix": sdx.fix_want = on
                else: sdx.smooth_want = on
                emit("info", f"{'sideways-shift fix' if path == '/stereofix' else 'smoothing'} requested: {'ON' if on else 'OFF'}"); self._send(200, "text/plain", b"ok")
            elif path == "/verbosity":
                S.verbosity = 1 if q.endswith("v=1") else 0
                emit("info", "speech level " + ("1: sparse hazard words + sounds" if S.verbosity else "0: sounds only (words for system messages)")); self._send(200, "text/plain", b"ok")
            elif path == "/test":
                kv = dict(x.split("=") for x in q.split("&") if "=" in x)
                SPEAKER.test(kv.get("kind", "obstacle"), float(kv.get("az", 0)), float(kv.get("urg", 0.6)), kv.get("alarm") == "1", float(kv.get("el", 0)))
                emit("info", f"TEST sound {kv.get('kind','obstacle')} az {kv.get('az',0)} el {kv.get('el',0)} urgency {kv.get('urg',0.6)}{' alarm' if kv.get('alarm')=='1' else ''}"); self._send(200, "text/plain", b"ok")
            elif path == "/wedge":
                kv = dict(x.split("=") for x in q.split("&") if "=" in x)
                if "show" in kv: WEDGE_STYLE["show"] = kv["show"] == "1"; emit("info", "region lines on camera images: " + ("ON" if WEDGE_STYLE["show"] else "OFF"))
                if kv.get("style") in ("ground", "planes"): WEDGE_STYLE["mode"] = kv["style"]; emit("info", f"wedge drawing style: {kv['style']}")
                try:
                    if kv.get("shape") in ("corridor", "wedge"): WEDGE["shape"] = kv["shape"]
                    if "width" in kv: WEDGE["half_width_m"] = float(min(1.5, max(0.2, float(kv["width"]))))
                    if "half" in kv: WEDGE["half_deg"] = float(min(45.0, max(5.0, float(kv["half"]))))
                    if "range" in kv: WEDGE["range_m"] = float(min(4.0, max(0.6, float(kv["range"]))))
                    emit("info", f"obstacle region: {WEDGE['shape']} " + (f"+/-{WEDGE['half_width_m']:.2f} m wide" if WEDGE["shape"] == "corridor" else f"+/-{WEDGE['half_deg']:.0f} deg") + f", <= {WEDGE['range_m']:.1f} m"); self._send(200, "text/plain", b"ok")
                except ValueError: self._send(400, "text/plain", b"bad number")
            elif path == "/calibrate": self._send(200, "text/html; charset=utf-8", CAL_PAGE.encode())
            elif path == "/calib/preview":
                if S.raw_pair is None: return self._send(503, "text/plain", b"no frames yet")
                self._send(200, "image/jpeg", CAL.preview(S.raw_pair))
            elif path == "/calib/status": self._send(200, "application/json", json.dumps(CAL.status()).encode())
            elif path == "/calib/grab":
                ok, msg = CAL.grab(); emit("info", "CALIB " + msg); self._send(200 if ok else 409, "text/plain", msg.encode())
            elif path == "/calib/undo":
                ok, msg = CAL.undo(); self._send(200 if ok else 409, "text/plain", msg.encode())
            elif path == "/record":
                self._send(200, "text/html; charset=utf-8", REC_PAGE.encode())
            elif path == "/review":
                self._send(200, "text/html; charset=utf-8", review.PAGE.encode())
            elif path == "/comparison" or path.startswith("/comparison/"):
                name = "index.html" if path in ("/comparison", "/comparison/") else path[len("/comparison/"):]; fp = review.comparison_file(name)
                if not fp: return self._send(404, "text/plain", b"no such file")
                ct = review.COMPARISON_TYPES.get(os.path.splitext(fp)[1], "application/octet-stream")
                if fp.endswith(".mp4"): self._send_file_range(fp, ct)         # videos: stream from disk, answer Range requests (seeking)
                else: self._send(200, ct, open(fp, "rb").read())
            elif path == "/review/index":
                kv = dict(x.split("=", 1) for x in q.split("&") if "=" in x); self._send(200, "application/json", review.index_json(kv.get("mode", "raw")))
            elif path == "/review/img":
                kv = dict(x.split("=", 1) for x in q.split("&") if "=" in x); fp = review.image_path(kv.get("w", ""), kv.get("f", ""), kv.get("mode", "raw"))
                if not fp: return self._send(404, "text/plain", b"no such image")
                with open(fp, "rb") as f: self._send(200, "image/jpeg", f.read())
            elif path == "/review/neural":
                kv = dict(x.split("=", 1) for x in q.split("&") if "=" in x); jp = review.neural_jpeg(kv.get("w", ""), kv.get("i", ""), kv.get("plain") == "1")
                if not jp: return self._send(404, "text/plain", b"no neural map")
                self._send(200, "image/jpeg", jp)
            elif path == "/review/depth":
                kv = dict(x.split("=", 1) for x in q.split("&") if "=" in x); fp = review.depth_tile(kv.get("w", ""), kv.get("i", ""), kv.get("m", ""))
                if not fp: return self._send(404, "text/plain", b"no depth map")
                self._send(200, "image/jpeg", open(fp, "rb").read())
            elif path == "/review/gt":
                kv = dict(x.split("=", 1) for x in q.split("&") if "=" in x)
                self._send(200 if review.set_gt(kv.get("w", ""), kv.get("i", ""), kv.get("v", "")) else 400, "text/plain", b"ok")
            elif path == "/review/mark":
                kv = dict(x.split("=", 1) for x in q.split("&") if "=" in x)
                self._send(200 if review.set_mark(kv.get("w", ""), kv.get("i", ""), kv.get("truth", "")) else 400, "text/plain", b"ok")
            elif path.startswith("/rec/"):
                kv = dict(x.split("=", 1) for x in q.split("&") if "=" in x)
                from urllib.parse import unquote
                cmd = path[5:]
                if cmd == "status": return self._send(200, "application/json", json.dumps(REC.status()).encode())
                if cmd == "delete":
                    if kv.get("confirm") != "yes": return self._send(400, "text/plain", b"confirmation missing")
                    ok, msg = delete_walk(unquote(kv.get("dir", "")), REC); emit("info", "RECORDING " + msg)
                    return self._send(200 if ok else 409, "text/plain", msg.encode())
                if cmd == "walk":
                    info = walk_info(unquote(kv.get("dir", "")))
                    return self._send(200, "application/json", json.dumps(info).encode()) if info else self._send(404, "text/plain", b"no such walk")
                if cmd == "frame":
                    try: fp = frame_path(unquote(kv.get("dir", "")), kv.get("i", "0"), kv.get("cam", "left"))
                    except ValueError: fp = None
                    if not fp: return self._send(404, "text/plain", b"no such frame")
                    with open(fp, "rb") as f: return self._send(200, "image/jpeg", f.read())
                if cmd == "list": return self._send(200, "application/json", json.dumps(list_walks()).encode())
                if cmd == "start": ok, msg = REC.start(unquote(kv.get("name", "")), kv.get("scenario", ""))
                elif cmd == "pause": ok, msg = REC.pause()
                elif cmd == "resume": ok, msg = REC.resume()
                elif cmd == "stop": ok, msg = REC.stop()
                elif cmd == "mark": ok, msg = REC.mark(kv.get("label", ""))
                else: return self._send(404, "text/plain", b"no such command")
                if ok and cmd in ("start", "pause", "resume", "stop"): emit("info", f"RECORDING {cmd}: {os.path.basename(msg) if cmd in ('start','stop') else ''}")
                self._send(200 if ok else 409, "text/plain", str(msg).encode())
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
    code = 0
    try:
        pipeline()
    except BaseException:
        import traceback; log("PIPELINE CRASHED:\n" + traceback.format_exc()); code = 1     # os._exit below would otherwise hide the traceback
    finally:
        log("shutdown complete")
        os._exit(code)   # skip interpreter teardown (hailort/picamera2 can crash during it and wedge the NPU)
