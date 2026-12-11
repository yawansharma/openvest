"""Cue arbiter (guide 9.1): rank by consequence, <= 3 simultaneous cues, alarm vs warn, hysteresis, one continuing sound per object.
Input: raw cues from perception. Output: cues for the audio engine + optional sparse speech + events for the dashboard."""
import math
from nav.audio_daemon import params

WEIGHT = {"system": 1.2, "drop": 1.0, "moving": 0.95, "overhead": 0.9, "obstacle": 0.7}
MAX_CUES, HOLD_S = 3, 0.6
ALARM_ON, ALARM_OFF = 0.75, 0.65
SPEAK_MIN_SEV, SPEAK_REPEAT_S = 0.25, 4.0
WORD = {"obstacle": "obstacle", "overhead": "head height object", "drop": "drop", "moving": "moving object"}


def where(az): return "left" if az < -14 else "right" if az > 14 else "ahead"


class Arbiter:
    def __init__(self, emit):
        self.emit, self.cues = emit, {}

    def update(self, raw, now, speech_level=0):
        """-> (audio_cues, speech[(pri,text,key)], summary[...])"""
        seen = set()
        for c in raw:
            key = f"{c['kind']}:{round(c['az'] / 20)}"                        # identity = kind + 20 degree azimuth bucket
            st = self.cues.get(key)
            if st is None:
                st = self.cues[key] = {"hits": 0, "sev": c["sev"], "alarm": False, "active": False, "spoken_at": -1e9, "spoken_alarm": False, "kind": c["kind"]}
            st["hits"] += 1; st["sev"] = 0.5 * st["sev"] + 0.5 * c["sev"]; st["az"], st["dist"], st["seen"] = c["az"], c["dist"], now
            st["note"] = c.get("note", ""); seen.add(key)
        for key in list(self.cues):
            st = self.cues[key]
            if key not in seen:
                st["hits"] = max(0, st["hits"] - 1)
                if now - st["seen"] > HOLD_S:                                  # hysteresis: hold 0.6 s after the hazard disappears
                    if st["active"]: self.emit("cue", f"{st['kind'].upper()} {where(st['az'])} ended", None, "")
                    del self.cues[key]
        ranked = sorted(((WEIGHT[s["kind"]] * (0.3 + s["sev"]), k) for k, s in self.cues.items() if s["hits"] >= 2 and s["sev"] > 0.02), reverse=True)
        top = {k for _, k in ranked[:MAX_CUES]}
        audio, speech, summary = [], [], []
        for k, s in self.cues.items():
            was_alarm = s["alarm"]
            if s["sev"] >= ALARM_ON: s["alarm"] = True
            elif s["sev"] < ALARM_OFF: s["alarm"] = False
            if k in top:
                if not s["active"]:
                    s["active"] = True
                    self.emit("cue", f"{s['kind'].upper()} {where(s['az'])} {s['dist']:.1f} m urgency {s['sev']:.2f}{' ALARM' if s['alarm'] else ''}{' ('+s['note']+')' if s['note'] else ''}", None,
                              f"az {s['az']:.0f} deg")
                elif s["alarm"] != was_alarm:
                    self.emit("cue", f"{s['kind'].upper()} {where(s['az'])} -> {'ALARM (beeps 30% faster)' if s['alarm'] else 'warn'} at {s['dist']:.1f} m", None, "")
                audio.append({"id": k, "kind": s["kind"], "az": round(s["az"], 1), "urg": round(s["sev"], 2), "alarm": s["alarm"], "dist": round(s["dist"], 2)})
                f, d, tone, per = params(s["kind"], s["sev"], s["alarm"])
                summary.append({"kind": s["kind"], "az": round(s["az"]), "dist": round(s["dist"], 1), "urg": round(s["sev"], 2), "alarm": s["alarm"],
                                "tone": tone, "freq": round(f), "period_s": round(per, 2), "gain": round(0.55 / (1 + 0.12 * max(0.0, s["dist"] - 1)), 2)})
                if speech_level >= 1 and s["sev"] > SPEAK_MIN_SEV and now - s["spoken_at"] >= SPEAK_REPEAT_S and (s["spoken_at"] < 0 or (s["alarm"] and not s["spoken_alarm"])):
                    m = max(1, round(s["dist"]))
                    speech.append((1, f"{WORD[s['kind']]} {where(s['az'])}, {m} {'meter' if m == 1 else 'meters'}" if s["kind"] != "drop" else "drop ahead", k))
                    s["spoken_at"], s["spoken_alarm"] = now, s["alarm"]
            elif s["active"]:
                s["active"] = False; self.emit("cue", f"{s['kind'].upper()} {where(s['az'])} no longer in top {MAX_CUES} / below threshold", None, "")
        return audio, speech, summary
