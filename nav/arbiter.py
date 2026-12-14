"""Cue arbiter (guide 9.1): rank by consequence, <= 3 simultaneous cues, alarm vs warn, hysteresis, one continuing sound per object.
Input: raw cues from perception. Output: cues for the audio engine + optional sparse speech + events for the dashboard."""
import math
from nav.audio_daemon import params
from nav.hazards import WEDGE, centre_band, near_m, SIDE_RANGE_M

WEIGHT = {"system": 1.2, "stop": 1.1, "steer": 1.0, "drop": 1.0, "moving": 0.95, "overhead": 0.9, "obstacle": 0.7}
MAX_CUES, HOLD_S = 4, 0.6
SOUND_CENTRE_DEG, SOUND_HYST_DEG = 8.0, 2.5   # |bearing| below 8 deg = "centre" (both earbuds); measured on 3 left-obstacle walks: the old 18.6 deg band put 72% of left-side obstacles in BOTH ears
PAN_GAIN = 2.5          # the camera sees only about +-35 deg: spread that over the full left-right sound field (+-90 deg) so direction is easy to hear


def side_position(s):
    """-90 left earbud only, 0 both, +90 right earbud only, with hysteresis so a bearing hovering at the boundary does not flip sides."""
    a, pos, b, h = s.get("azs", s["az"]), s.get("pos"), SOUND_CENTRE_DEG, SOUND_HYST_DEG
    if pos is None: pos = -90 if a < -b else 90 if a > b else 0
    elif pos == 0: pos = -90 if a < -(b + h) else 90 if a > b + h else 0
    elif pos == -90 and a > -(b - h): pos = 0 if a < b + h else 90
    elif pos == 90 and a < b - h: pos = 0 if a > -(b + h) else -90
    s["pos"] = pos; return pos


def pan(az): return max(-90.0, min(90.0, az * PAN_GAIN))
ALARM_ON, ALARM_OFF = 0.75, 0.65
SPEAK_MIN_SEV, SPEAK_REPEAT_S = 0.25, 4.0
WORD = {"steer": "move", "stop": "stop", "obstacle": "obstacle", "overhead": "head height object", "drop": "drop", "moving": "moving object"}


def label(s):
    if s["kind"] == "steer": return f"MOVE {where(s['az']).upper()}"
    if s["kind"] == "stop": return "STOP"
    return f"{s['kind'].upper()} {where(s['az'])}"


def where(az): return "left" if az < -centre_band() else "right" if az > centre_band() else "ahead"


class Steer:
    """Turns hazards into ONE instruction: which way to move. Silent unless something is in the walking path.
    Side obstacles outside the path produce no sound; they only decide which side is free."""
    DROP_EXTRA, NEED_M = 0.3, 1.5
    @property
    def ON_M(self): return WEDGE["range_m"]
    @property
    def OFF_M(self): return WEDGE["range_m"] + 0.3

    def __init__(self): self.active, self.dir = False, 0

    def decide(self, raw):
        lim = self.OFF_M if self.active else self.ON_M
        haz = [c for c in raw if c["zone"] == "ahead" and c["dist"] < lim + (self.DROP_EXTRA if c["kind"] == "drop" else 0)]
        if not haz: self.active, self.dir = False, 0; return []
        self.active = True
        h = min(haz, key=lambda c: c["dist"])
        clear = {z: min((c["dist"] for c in raw if c["zone"] == z), default=9.0) for z in ("left", "right")}
        need = max(self.NEED_M, min(h["dist"] + 0.5, 2.5))
        ok = {z: clear[z] >= need for z in clear}
        sev = max(0.05, ramp_sev(h["dist"]))
        if not any(ok.values()):
            self.dir = 0
            return [{"kind": "stop", "az": 0.0, "dist": h["dist"], "sev": sev, "zone": "ahead", "note": f"{h['kind']} ahead {h['dist']:.1f} m, both sides blocked"}]
        if self.dir and ok["left" if self.dir < 0 else "right"] and not (ok["left" if self.dir > 0 else "right"] and clear["left" if self.dir > 0 else "right"] > clear["left" if self.dir < 0 else "right"] + 0.5):
            d = self.dir
        elif ok["left"] and ok["right"]: d = -1 if clear["left"] > clear["right"] + 0.3 else 1 if clear["right"] > clear["left"] + 0.3 else (-1 if h["az"] >= 0 else 1)
        else: d = -1 if ok["left"] else 1
        self.dir = d
        return [{"kind": "steer", "az": 40.0 * d, "dist": h["dist"], "sev": sev, "zone": "ahead",
                 "note": f"{h['kind']} ahead {h['dist']:.1f} m, {'left' if d < 0 else 'right'} side clear"}]


def ramp_sev(d): R = WEDGE["range_m"]; n = near_m(); return max(0.0, min(1.0, (R - d) / max(0.2, R - n)))


class Arbiter:
    def __init__(self, emit):
        self.emit, self.cues = emit, {}
        self.steer_since, self.steer_gone = None, None

    @staticmethod
    def words(s, now):
        """Spoken guidance: 'Move left' when the instruction starts, 'Approaching obstacle in N metres, move left' as it closes in."""
        if s["kind"] not in ("steer", "stop"): return None
        last, d = s.get("say"), s["dist"]; m = max(1, round(d)); unit = "metre" if m == 1 else "metres"; side = where(s["az"])
        if s["kind"] == "stop":
            txt = f"Stop. Obstacle in {m} {unit}" if last is None or now - last[0] >= 3.0 else None
        elif last is None: txt = f"Move slightly {side}"
        elif last[1] - d >= 0.7 and now - last[0] >= 1.2: txt = f"Approaching obstacle in {m} {unit}, move {side}"
        else: txt = None
        if txt: s["say"] = (now, d)
        return txt

    def update(self, raw, now, speech_level=0):
        """-> (audio_cues, speech[(pri,text,key)], summary[...])"""
        seen = set()
        keys_now = {f"{c['kind']}:{round(c['az'] / 20)}" for c in raw}
        for k in [k for k, s in self.cues.items() if s["kind"] in ("steer", "stop") and k not in keys_now]: del self.cues[k]
        for c in raw:
            key = f"{c['kind']}:{round(c['az'] / 20)}"                        # identity = kind + 20 degree azimuth bucket
            st = self.cues.get(key)
            if st is None:
                st = self.cues[key] = {"hits": 0, "sev": c["sev"], "alarm": False, "active": False, "spoken_at": -1e9, "spoken_alarm": False, "kind": c["kind"]}
            st["hits"] += 1; st["sev"] = 0.5 * st["sev"] + 0.5 * c["sev"]; st["dist"] = c["dist"] if st["hits"] <= 1 else 0.5 * st.get("dist", c["dist"]) + 0.5 * c["dist"]; st["az"], st["seen"] = c["az"], now; st["azs"] = c["az"] if st["hits"] <= 1 else 0.6 * st.get("azs", c["az"]) + 0.4 * c["az"]; e = c.get("el", 0.0); st["els"] = e if st["hits"] <= 1 else 0.6 * st.get("els", e) + 0.4 * e      # smoothed bearing: the beep must not jitter sideways
            st["note"] = c.get("note", ""); seen.add(key)
        for key in list(self.cues):
            st = self.cues[key]
            if key not in seen:
                st["hits"] = max(0, st["hits"] - 1)
                if now - st["seen"] > HOLD_S:                                  # hysteresis: hold 0.6 s after the hazard disappears
                    if st["active"]: self.emit("cue", f"{st['kind'].upper()} {where(st['az'])} ended", None, "")
                    del self.cues[key]
        ranked = sorted(((WEIGHT[s["kind"]] * (0.3 + s["sev"]), k) for k, s in self.cues.items() if s["hits"] >= (2 if s["dist"] < 1.0 else 3) and s["sev"] > 0.02), reverse=True)
        top = {k for _, k in ranked[:MAX_CUES]}
        audio, speech, summary = [], [], []
        for k, s in self.cues.items():
            was_alarm = s["alarm"]
            if s["sev"] >= ALARM_ON: s["alarm"] = True
            elif s["sev"] < ALARM_OFF: s["alarm"] = False
            if k in top:
                if not s["active"]:
                    s["active"] = True
                    self.emit("cue", f"{label(s)} urgency {s['sev']:.2f}{' ALARM' if s['alarm'] else ''}{' ('+s['note']+')' if s['note'] else ' '+format(s['dist'],'.1f')+' m'}", None,
                              f"az {s['az']:.0f} deg")
                elif s["alarm"] != was_alarm:
                    self.emit("cue", f"{label(s)} -> {'ALARM (beeps faster)' if s['alarm'] else 'warn'} at {s['dist']:.1f} m", None, "")
                qaz = side_position(s)                                                                          # THREE clear positions: left earbud only / right earbud only / both (centre)
                if s["kind"] != "steer": audio.append({"id": k, "kind": s["kind"], "az": qaz, "el": round(max(-70.0, min(70.0, s.get("els", 0.0))), 1), "urg": round(s["sev"], 2), "alarm": s["alarm"], "dist": round(s["dist"], 2)})
                f, d, tone, per = params(s["kind"], s["sev"], s["alarm"])
                gain_shown = 0.55 / (1 + 0.12 * max(0.0, s["dist"] - 1))
                if s["kind"] == "obstacle":                                       # same distance code as nav/audio_daemon.py Engine.beep
                    f = 500.0 * 3.0 ** max(0.0, min(1.0, (1.0 - s["dist"]) / 0.6)); gain_shown = min(0.9, 0.30 / max(s["dist"], 0.33))
                summary.append({"id": k, "kind": s["kind"], "az": qaz if s["kind"] != "steer" else round(s["az"]), "el": round(s.get("els", 0.0)), "dist": round(s["dist"], 1), "urg": round(s["sev"], 2), "alarm": s["alarm"],
                                "tone": tone, "freq": round(f), "period_s": round(per, 2), "gain": round(gain_shown, 2)})
                txt = self.words(s, now) if speech_level >= 1 else None
                if txt: speech.append((1, txt, k))
            elif s["active"]:
                s["active"] = False; self.emit("cue", f"{label(s)} dropped", None, "")
        steering = any(s["active"] and s["kind"] in ("steer", "stop") for s in self.cues.values())
        if steering:
            self.steer_since = self.steer_since or now; self.steer_gone = None
        elif self.steer_since:
            self.steer_gone = self.steer_gone or now
            if now - self.steer_gone >= 0.8:                                          # nudge over for good (not just a left/right flip)
                if speech_level >= 1 and now - self.steer_since >= 1.0:
                    speech.append((2, "Walk straight", "straight")); self.emit("cue", "path clear: walk straight", None, "")
                self.steer_since = self.steer_gone = None
        if audio:                                                                   # ONE sound at a time: the most urgent obstacle
            best = max(audio, key=lambda c: WEIGHT[c["kind"]] * (0.3 + c["urg"]))
            audio = [best]; summary = [x for x in summary if x["kind"] == "steer" or x["id"] == best["id"]]
        return audio, speech, summary


class Gate:
    """Which detections are close enough to make a sound (silent otherwise). Hysteresis stops flicker at the boundary."""

    def __init__(self): self.on = set()

    def filter(self, cues):
        """The wedge sounds up to its range; objects BESIDE it (left / right flank) sound only when really close (SIDE_RANGE_M), each in its own earbud."""
        out, on = [], set()
        for c in cues:
            key = (c["zone"], c["kind"])
            rng = WEDGE["range_m"] if c["zone"] == "ahead" else SIDE_RANGE_M
            lim = rng + (0.3 if c["kind"] == "drop" else 0) + (0.25 if key in self.on else 0)
            if c["dist"] < lim: out.append(c); on.add(key)
        self.on = on
        return out
