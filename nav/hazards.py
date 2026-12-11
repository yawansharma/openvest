"""Turn depth + detections into hazards and decide what to say. Pure logic (no hardware) so it is testable."""
import math, collections
import numpy as np

CAM_HEIGHT_M = 1.3      # camera height above ground (chest mounted) - EDIT for your vest
PITCH_DOWN_DEG = 0.0    # camera tilt below horizontal - EDIT after mounting (see docs/MOUNTING.md)
PATH_HALF_WIDTH = 0.45  # metres either side of the walker's centre line
SIDE_WIDTH = 1.3        # side zones extend this far beyond the path
H_MAX = 2.00            # ignore anything above head height
NOISE_K = 0.015         # guide 6.3: k = h_cam * sigma_d / (f*B)  (1.3 * 0.3px / (537 * 0.0597) = 0.012, rounded up)
OBST_BASE, OBST_SIGMAS = 0.15, 2.5   # obstacle if height > 0.15 + 2.5*sigma_h(range)

def sigma_h(r): return NOISE_K * r + 0.01
MAX_RANGE = 5.0
MIN_POINTS = 90         # min depth pixels in a zone to count as an obstacle (rejects speckle)

STOP_DIST, WARN_DIST, SIDE_DIST = 1.0, 2.2, 0.9
OBJ_RANGE = 5.0
PRIORITY_CLASSES = {"person", "car", "bus", "truck", "motorcycle", "bicycle", "dog", "cat", "horse", "cow", "sheep"}
VEHICLES = {"car", "bus", "truck", "motorcycle", "bicycle"}
STATIC_CLASSES = {"chair", "couch", "bench", "dining table", "potted plant", "fire hydrant", "suitcase"}
STATIC_RANGE = 2.5      # static furniture/obstacles are only announced when this close (metres)


class Geometry:
    """Pixel+depth -> forward distance F, lateral X (right +), height above ground h."""
    def __init__(self, sd, cam_height=CAM_HEIGHT_M, pitch_deg=PITCH_DOWN_DEG):
        h, w = sd.size[::-1]
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.xr, self.yr = (u - sd.cx) / sd.f, (v - sd.cy) / sd.f
        self.cam_height, self.th = cam_height, math.radians(pitch_deg)

    def set(self, cam_height, pitch_deg):
        self.cam_height, self.th = cam_height, math.radians(pitch_deg)

    def project(self, depth):
        z = depth
        x, y = self.xr * z, self.yr * z
        c, s = math.cos(self.th), math.sin(self.th)
        return z * c - y * s, x, self.cam_height - (z * s + y * c)   # F, X, height


def obstacle_mask(depth, geo, proj=None):
    """Pixels the zone logic counts as obstacle (for the evaluation overlay)."""
    F, X, Hh = proj if proj is not None else geo.project(depth)
    return (np.isfinite(F) & (F > 0.3) & (F < MAX_RANGE) & (Hh > OBST_BASE + OBST_SIGMAS * sigma_h(F)) & (Hh < H_MAX)
            & (np.abs(X) < PATH_HALF_WIDTH + SIDE_WIDTH))


def ramp(d, near, far):
    """Severity 1.0 at <= near metres, 0.0 at >= far metres (guide 6.4)."""
    return float(np.clip((far - d) / (far - near), 0.0, 1.0))


def analyse_cues(depth, geo, proj=None):
    """Nearest obstacle cluster per zone -> cues dict(kind, az, dist, sev). kind = obstacle | overhead (guide 6.4)."""
    F, X, Hh = proj if proj is not None else geo.project(depth)
    ok = np.isfinite(F) & (F > 0.3) & (F < MAX_RANGE) & (Hh > OBST_BASE + OBST_SIGMAS * sigma_h(F)) & (Hh < H_MAX)
    zones = {"left": (-PATH_HALF_WIDTH - SIDE_WIDTH, -PATH_HALF_WIDTH), "ahead": (-PATH_HALF_WIDTH, PATH_HALF_WIDTH),
             "right": (PATH_HALF_WIDTH, PATH_HALF_WIDTH + SIDE_WIDTH)}
    cues = []
    for name, (a, b) in zones.items():
        m = ok & (X >= a) & (X < b)
        if m.sum() < MIN_POINTS: continue
        f, x, hh = F[m], X[m], Hh[m]
        sel = f <= np.percentile(f, 3) + 0.5                          # nearest cluster: within 0.5 m of the 3rd-percentile range
        if sel.sum() < max(25, MIN_POINTS // 3): continue
        d = float(np.median(f[sel])); az = math.degrees(math.atan2(float(np.median(x[sel])), d))
        hs = hh[sel]
        overhead = float(np.percentile(hs, 5)) > 0.5 and float((hs < 0.6).mean()) < 0.3 and d >= 1.8   # inside 1.8 m everything is an obstacle
        sev = ramp(d, 1.5, 3.0) if name == "ahead" else ramp(d, 1.0, 2.5)
        cues.append({"kind": "overhead" if overhead else "obstacle", "az": az, "dist": d, "sev": sev, "zone": name})
    return cues


def floor_cues(floor):
    """Floor analysis (nav/floor.py) -> cues. Drops use thresholds 0.5 m longer than obstacles (guide 6.5)."""
    cues = []
    if not floor: return cues
    if floor.get("drop"): cues.append({"kind": "drop", "az": 0.0, "dist": float(floor["drop"][0]), "sev": ramp(floor["drop"][0], 2.0, 3.5), "zone": "ahead"})
    if floor.get("step_up"): cues.append({"kind": "obstacle", "az": 0.0, "dist": float(floor["step_up"][0]), "sev": ramp(floor["step_up"][0], 1.0, 2.5), "zone": "ahead", "note": "step"})
    return cues


def thresholds():
    return {"stop_m": 1.875, "warn_m": 3.0, "side_m": 1.375, "alarm_severity": 0.75, "obj_range_m": OBJ_RANGE, "static_range_m": STATIC_RANGE,
            "path_half_width_m": PATH_HALF_WIDTH, "side_width_m": SIDE_WIDTH, "obstacle_base_m": OBST_BASE, "sigmas": OBST_SIGMAS,
            "noise_k": NOISE_K, "h_max_m": H_MAX, "min_points": MIN_POINTS}


def analyse_zones(depth, geo, proj=None):
    """-> dict zone -> nearest obstacle distance in metres or None, for left/ahead/right."""
    F, X, Hh = proj if proj is not None else geo.project(depth)
    ok = np.isfinite(F) & (F > 0.3) & (F < MAX_RANGE) & (Hh > OBST_BASE + OBST_SIGMAS * sigma_h(F)) & (Hh < H_MAX)
    zones = {"left": (-PATH_HALF_WIDTH - SIDE_WIDTH, -PATH_HALF_WIDTH), "ahead": (-PATH_HALF_WIDTH, PATH_HALF_WIDTH),
             "right": (PATH_HALF_WIDTH, PATH_HALF_WIDTH + SIDE_WIDTH)}
    out = {}
    for name, (a, b) in zones.items():
        m = ok & (X >= a) & (X < b)
        out[name] = float(np.percentile(F[m], 5)) if m.sum() >= MIN_POINTS else None
    return out


def object_distance(depth, box):
    """Median depth over the central part of a detection box; None if too few valid pixels."""
    x1, y1, x2, y2 = box; h, w = depth.shape
    cx, cy, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * 0.5, (y2 - y1) * 0.5
    xa, xb, ya, yb = int(max(0, cx - bw / 2)), int(min(w, cx + bw / 2)), int(max(0, cy - bh / 2)), int(min(h, cy + bh / 2))
    if xb <= xa or yb <= ya: return None
    v = depth[ya:yb, xa:xb]; v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size >= 25 else None


def bearing(cx_px, sd):
    return math.degrees(math.atan2(cx_px - sd.cx, sd.f))


def direction(deg):
    return "on your left" if deg < -14 else "on your right" if deg > 14 else "ahead"


def say_dist(d):
    if d < 0.75: return "less than one meter"
    r = round(d * 2) / 2
    return ("%g meter" if r == 1 else "%g meters") % r


class AlertPolicy:
    """Decides what to say. update() returns a list of (priority, key, text); lower priority number = more urgent."""
    def __init__(self):
        self.hist = {z: collections.deque(maxlen=3) for z in ("left", "ahead", "right")}
        self.last = {}   # key -> (time, distance)
        self.smoothed = {}
        self.fhist = {k: collections.deque(maxlen=3) for k in ("drop", "step_up", "stairs")}

    def _smooth(self, zone, d):
        self.hist[zone].append(d if d is not None else 99.0)
        s = float(np.median(self.hist[zone]))
        return None if s >= 99 else s

    def _due(self, key, now, every, dist=None, closer_by=None):
        t, d0 = self.last.get(key, (-1e9, None))
        if now - t >= every or (closer_by is not None and d0 is not None and dist is not None and d0 - dist >= closer_by):
            self.last[key] = (now, dist); return True
        return False

    def _floor_confirmed(self, kind, val):
        self.fhist[kind].append(val)
        hits = [v for v in self.fhist[kind] if v]
        return (np.median([v[0] for v in hits]) if len(hits) >= 2 and not isinstance(hits[0], bool) else None) if kind != "stairs" else (True if len(hits) >= 2 else None)

    def update(self, zones, objects, now, floor=None):
        msgs = []
        if floor is not None:               # only when the camera has been levelled (see nav/floor.py)
            d = self._floor_confirmed("drop", floor["drop"])
            if d is not None and d < 3.0 and self._due("floor:drop", now, 2.0):
                msgs.append((0, "drop", f"Stop. Drop ahead, {say_dist(d)}"))
            st = self._floor_confirmed("stairs", floor["stairs"] or None)
            u = self._floor_confirmed("step_up", floor["step_up"])
            if st and self._due("floor:stairs", now, 4.0):
                msgs.append((1, "stairs", "Stairs ahead"))
            elif u is not None and u < 2.5 and self._due("floor:step", now, 4.0):
                msgs.append((1, "step", f"Step up ahead, {say_dist(u)}"))
        z = {k: self._smooth(k, v) for k, v in zones.items()}
        self.smoothed = z
        a = z["ahead"]
        if a is not None and a < STOP_DIST:
            if self._due("stop", now, 1.5):
                msgs.append((0, "stop", "Stop. Obstacle ahead"))
        elif a is not None and a < WARN_DIST:
            if self._due("ahead", now, 3.0, a, 0.7):
                msgs.append((1, "ahead", f"Obstacle ahead, {say_dist(a)}"))
        for side in ("left", "right"):
            if z[side] is not None and z[side] < SIDE_DIST and self._due(side, now, 4.0):
                msgs.append((2, side, f"Obstacle on your {side}"))
        # objects: nearest first
        cands = []
        for o in objects:
            d = o.get("dist")
            if d is None or d > OBJ_RANGE or o["label"] not in PRIORITY_CLASSES | STATIC_CLASSES: continue
            if o["label"] in STATIC_CLASSES and d > STATIC_RANGE: continue
            cands.append(o)
        cands.sort(key=lambda o: o["dist"])
        n = 0
        for o in cands:
            where = direction(o["bearing"])
            key = f"obj:{o['label']}:{where}"
            if self._due(key, now, 8.0, o["dist"], 1.0):
                pri = 1 if (o["label"] in VEHICLES and o["dist"] < 4 and where != "on your right") else 3
                msgs.append((pri, key, f"{o['label']}, {say_dist(o['dist'])}, {where}")); n += 1
                if n >= 2: break
        return sorted(msgs)
