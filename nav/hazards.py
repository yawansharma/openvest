"""Turn depth + detections into hazards and decide what to say. Pure logic (no hardware) so it is testable."""
import math, os, collections
import cv2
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
EDGE_MARGIN_PX = 4.0      # see Geometry.project
MIN_BLOB_PX, MIN_BLOB_SIDE = 600, 22      # a real obstacle is a solid blob at least ~0.1 m across at 2 m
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
        self.u, self.fB = u, sd.f * sd.B
        self.cam_height, self.th = cam_height, math.radians(pitch_deg)

    def set(self, cam_height, pitch_deg):
        self.cam_height, self.th = cam_height, math.radians(pitch_deg)

    def project(self, depth):
        # Left-edge strip: a left-image pixel at column u with disparity d = f*B/z has its partner at column u-d in the right image; if that is
        # off the picture (u < d + margin) the stereo network is guessing, and it guesses 'very near' (marked false alarms on walls and plants at the picture edge).
        with np.errstate(divide="ignore", invalid="ignore"):
            blind = self.u < self.fB / depth + EDGE_MARGIN_PX
        z = np.where(blind, np.nan, depth).astype(depth.dtype, copy=False)
        x, y = self.xr * z, self.yr * z
        c, s = math.cos(self.th), math.sin(self.th)
        return z * c - y * s, x, self.cam_height - (z * s + y * c)   # F, X, height


# Obstacle region = a WEDGE seen from above: |azimuth| <= half_deg and radial distance <= range_m. Everything else is NOT an obstacle.
# The flanks (just outside the wedge) are only used silently, to decide which way is free to step. Live-adjustable from the dashboard.
WEDGE = {"shape": "corridor", "half_width_m": 0.6, "flank_width_m": 0.9, "half_deg": 20.0, "flank_deg": 25.0, "range_m": 1.0, "flank_range_m": 3.0}   # live-adjustable from the dashboard
# shape "corridor": constant-width lane (railway lines on the floor), forward limit range_m | shape "wedge": angular fan (radial lines), radial limit range_m
_ok_cache = [None, None]
_sec_cache = [None, None, None]


def half_angle_deg():
    """Angular half-width of the obstacle region at its far limit (used to decide left / centre / right wording and earbud)."""
    return WEDGE["half_deg"] if WEDGE["shape"] == "wedge" else math.degrees(math.atan2(WEDGE["half_width_m"], WEDGE["range_m"]))


def centre_band(): return max(6.0, 0.6 * half_angle_deg())          # |azimuth| below this = "straight ahead" for sound placement / wording


def sectors(F, X):
    """-> in_region (any range), ahead (in region AND within range), flank (just outside the region, silent context), distance measure d
    (forward distance for the corridor, radial distance for the wedge)."""
    key = tuple(WEDGE.values())
    if _sec_cache[0] is F and _sec_cache[1] == key: return _sec_cache[2]
    aX = np.abs(X); R, FR = WEDGE["range_m"], WEDGE["flank_range_m"]
    if WEDGE["shape"] == "corridor":
        W = WEDGE["half_width_m"]; fw = W + WEDGE["flank_width_m"]
        inw = (aX <= W) & (F > 0)
        res = (inw, inw & (F <= R), (~inw) & (aX <= fw) & (F > 0) & (F <= FR), F)
    else:
        r2 = F * F + X * X
        t = math.tan(math.radians(WEDGE["half_deg"])); tf = math.tan(math.radians(WEDGE["half_deg"] + WEDGE["flank_deg"]))
        inw = aX <= F * t
        res = (inw, inw & (r2 <= R ** 2), (~inw) & (aX <= F * tf) & (r2 <= FR ** 2), np.sqrt(r2))
    _sec_cache[0], _sec_cache[1], _sec_cache[2] = F, key, res
    return res


def obstacle_ok(F, X, Hh):
    """Candidate obstacle pixels (any direction within 70 deg, up to MAX_RANGE) with stereo speckle removed: opening + connected blobs that are
    big, compact and solid. Thin streaks / scattered specks (typical SGBM mismatches on blank or dark surfaces) are NOT obstacles."""
    if _ok_cache[0] is F: return _ok_cache[1]
    raw = (np.isfinite(F) & (F > 0.3) & (F < MAX_RANGE) & (Hh > OBST_BASE + OBST_SIGMAS * sigma_h(F)) & (Hh < H_MAX)
           & (np.abs(X) < 2.7 * F)).astype(np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        keep[i] = a >= MIN_BLOB_PX and w >= MIN_BLOB_SIDE and hh >= MIN_BLOB_SIDE and a >= 0.35 * w * hh
    ok = keep[lab]
    _ok_cache[0], _ok_cache[1] = F, ok
    return ok


def plane_like(depth, mask):
    """Is the candidate region a floor/ceiling-type plane (inverse depth changes steadily with image ROW) rather than something
    standing up facing the camera (a person / wall: nearly constant depth down the rows)?  -> (r2, relative change over the rows).
    Used only while the camera is not levelled, to tell 'ceiling seen at the wrong tilt' from 'a person right in front'."""
    ys, _ = np.nonzero(mask)
    if len(ys) < 500: return 0.0, 0.0
    z = 1.0 / depth[mask].astype(np.float64)
    A = np.vstack([ys, np.ones_like(ys)]).T.astype(np.float64)
    c, *_ = np.linalg.lstsq(A, z, rcond=None); res = z - A @ c
    ss = ((z - z.mean()) ** 2).sum()
    r2 = 1.0 - (res ** 2).sum() / ss if ss > 0 else 0.0
    return float(r2), float(abs(c[0]) * (ys.max() - ys.min()) / max(z.mean(), 1e-6))


def unlevelled_filter(raw, depth, geo, proj):
    """Camera tilt not known yet: hold back a floor/ceiling-like plane (wrong-tilt artefact), keep only very close cues otherwise.
    -> (cues, plane_warning, info).  One implementation shared by the live pipeline and tools/replay.py."""
    regs = obstacle_regions(depth, geo, proj); big = float(sum(m.mean() for m in regs))
    r2, rel = plane_like(depth, regs[0] | regs[1]) if big > 0.25 else (0.0, 0.0)
    if big > 0.25 and r2 > 0.7 and rel > 0.4: return [], True, (big, r2)
    return [c for c in raw if c["dist"] < 1.2], False, (big, r2)


def obstacle_regions(depth, geo, proj=None):
    """-> (counted, ignored) masks for the overlay. counted = inside the wedge and range; ignored = looks like an obstacle but is outside it."""
    F, X, Hh = proj if proj is not None else geo.project(depth)
    ok = obstacle_ok(F, X, Hh); _, ahead, _, _ = sectors(F, X)
    return ok & ahead, ok & ~ahead


def obstacle_mask(depth, geo, proj=None): return obstacle_regions(depth, geo, proj)[0]


def near_m(): return min(0.8, 0.6 * WEDGE["range_m"])          # full urgency at/inside this distance (scales with the range limit)


def ramp(d, near, far):
    """Severity 1.0 at <= near metres, 0.0 at >= far metres (guide 6.4)."""
    return float(np.clip((far - d) / (far - near), 0.0, 1.0))


SOLID_PX = int(os.environ.get('SOLID_PX', 5000)); CLUSTER_TRIES = int(os.environ.get('CLUSTER_TRIES', 3)); SIDE_RANGE_M = float(os.environ.get('SIDE_RANGE_M', 1.0))          # largest connected mass of the nearest cluster, at <= 1.15 m (recorded walks: real obstacles p10 5300 px, clear-walk phantoms p95 1900 px)


def _solid(m, sel, d):
    """Is the nearest cluster one SOLID mass big enough for its distance?  Pixel size falls with 1/d^2, so the limit does too (floor 600 px)."""
    need = int(max(MIN_BLOB_PX, min(SOLID_PX, SOLID_PX * (1.15 / max(d, 0.3)) ** 2)))
    ys, xs = np.nonzero(m); k = np.zeros(m.shape, np.uint8); k[ys[sel], xs[sel]] = 1
    k = cv2.morphologyEx(k, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(k, connectivity=8)
    return n > 1 and int(st[1:, cv2.CC_STAT_AREA].max()) >= need


def analyse_cues(depth, geo, proj=None, dbg=None):
    """Nearest solid cluster per sector -> cues dict(kind, az, dist, sev, zone). 'ahead' cues exist ONLY inside the wedge and within range;
    left/right cues are flank context for choosing the free side (they are never played as sounds)."""
    F, X, Hh = proj if proj is not None else geo.project(depth)
    ok = obstacle_ok(F, X, Hh); inw, ahead, flank, r = sectors(F, X)
    cues = []
    for name, m in (("left", ok & flank & (X < 0)), ("ahead", ok & ahead), ("right", ok & flank & (X > 0))):
        if m.sum() < MIN_POINTS: continue
        rr, x, f, hh = r[m], X[m], F[m], Hh[m]
        left = np.ones(rr.shape, bool); sel = None
        for _ in range(CLUSTER_TRIES):                                # nearest SOLID cluster: a small phantom in front must not hide a real object behind it
            if left.sum() < MIN_POINTS: break
            s_ = left & (rr <= np.percentile(rr[left], 3) + 0.4)      # nearest cluster: within 0.4 m of the 3rd-percentile range
            if s_.sum() >= max(25, MIN_POINTS // 3) and _solid(m, s_, float(np.median(rr[s_]))): sel = s_; break   # fragments / edge strips are not obstacles
            left &= ~s_
        if sel is None: continue
        d = float(np.median(rr[sel]))
        az = math.degrees(math.atan2(float(np.median(x[sel])), float(np.median(f[sel]))))
        hs = hh[sel]
        el = math.degrees(math.atan2(float(np.median(hs)) - geo.cam_height, float(np.median(f[sel]))))   # vertical bearing of the object's centre relative to the camera (+ above, - below)
        overhead = float(np.percentile(hs, 5)) > 0.5 and float((hs < 0.6).mean()) < 0.3 and d >= 1.8   # inside 1.8 m everything is an obstacle
        sev = ramp(d, near_m(), WEDGE["range_m"]) if name == "ahead" else ramp(d, near_m(), SIDE_RANGE_M + 0.3)       # side objects sound only when really close (SIDE_RANGE_M)
        cues.append({"kind": "overhead" if overhead else "obstacle", "az": az, "el": el, "dist": d, "sev": sev, "zone": name})
        if dbg is not None:
            ys, xs = np.nonzero(m); k = np.zeros(m.shape, bool); k[ys[sel], xs[sel]] = True; dbg.append((name, k))
    return cues


def floor_cues(floor):
    """Floor analysis (nav/floor.py) -> cues. A drop is warned a bit earlier than an obstacle (guide 6.5); a step is treated like an obstacle."""
    cues = []
    if not floor: return cues
    if floor.get("drop"): cues.append({"kind": "drop", "az": 0.0, "el": -40.0, "dist": float(floor["drop"][0]), "sev": ramp(floor["drop"][0], near_m(), WEDGE["range_m"] + 0.3), "zone": "ahead"})
    if floor.get("step_up"): cues.append({"kind": "obstacle", "az": 0.0, "el": -40.0, "dist": float(floor["step_up"][0]), "sev": ramp(floor["step_up"][0], near_m(), WEDGE["range_m"]), "zone": "ahead", "note": "step"})
    return cues


def thresholds():
    return {"shape": WEDGE["shape"], "half_width_m": WEDGE["half_width_m"], "flank_width_m": WEDGE["flank_width_m"],
            "wedge_half_deg": WEDGE["half_deg"], "wedge_range_m": WEDGE["range_m"], "flank_deg": WEDGE["flank_deg"], "flank_range_m": WEDGE["flank_range_m"],
            "alarm_severity": 0.75, "centre_band_deg": round(centre_band(), 1), "obstacle_base_m": OBST_BASE, "sigmas": OBST_SIGMAS,
            "noise_k": NOISE_K, "h_max_m": H_MAX, "min_points": MIN_POINTS, "min_blob_px": MIN_BLOB_PX}


def analyse_zones(depth, geo, proj=None):
    """-> dict zone -> nearest obstacle radial distance (m) or None. ahead = inside the wedge (ANY range up to 5 m, so you can see what is ignored for being far),
    left/right = flank sectors (context only, never alarms)."""
    F, X, Hh = proj if proj is not None else geo.project(depth)
    ok = obstacle_ok(F, X, Hh); inw, ahead, flank, r = sectors(F, X)
    out = {}
    for name, m in (("left", ok & flank & (X < 0)), ("ahead", ok & inw), ("right", ok & flank & (X > 0))):
        out[name] = float(np.percentile(r[m], 5)) if m.sum() >= MIN_POINTS else None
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
