#!/usr/bin/env python3
"""Audio engine (guide ch.9) in its OWN small process: mixes spatial hazard cues + speech into ONE low-latency PipeWire stream.
It is a separate process on purpose: forking from the main process after the Hailo NPU is initialised hangs the NPU.

stdin = JSON lines:
  {"op":"cues","cues":[{"id","kind","az","urg","alarm","dist"}...]}   current active hazard cues (replaced each message; expire after 0.8 s)
  {"op":"system","on":true|false}                                      system fault pulse (guide: low triple pulse, repeats while problem persists)
  {"op":"say","text":..., "pri":0..3}                                  speech (priority interrupt, beeps duck to 35 % meanwhile)
  {"op":"volume","v":0..1}   {"op":"test","kind":..., "az":..., "urg":..., "alarm":...}"""
import os, sys, io, json, time, wave, fcntl, subprocess, threading, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nav.sound import spatial_pcm, SR

CH = 960                      # 20 ms chunks
TTL = 0.8                     # hazard cues vanish if the main process stops updating them (stale = unsafe)
DUCK = 0.35


def params(kind, urg, alarm):
    """Sound design table (guide 9.2): returns freq, dur, tone kind, period (s)."""
    u = max(0.0, min(1.0, urg))
    if kind == "drop":       f, d, k, per = 420, 0.24, "chirp_down", 0.9 - 0.65 * u
    elif kind == "overhead": f, d, k, per = 1000 + 400 * u, 0.18, "chirp_up", 0.9 - 0.6 * u
    elif kind == "moving":   f, d, k, per = 750 + 250 * u, 0.22, "warble", 0.8 - 0.55 * u
    elif kind == "system":   f, d, k, per = 300, 0.14, "system", 1.2
    elif kind == "steer":    f, d, k, per = 650 + 250 * u, 0.09, "beep", 1.0 - 0.55 * u     # guidance beep, panned toward the way to GO
    elif kind == "stop":     f, d, k, per = 450, 0.20, "warble", 0.6                        # no free side: stop
    else:                    f, d, k, per = 600 + 500 * u, 0.10, "beep", 0.9 - 0.6 * u          # obstacle
    return f, d, k, per / (1.3 if alarm else 1.0)                                              # alarms repeat 30 % faster


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.cues, self.cue_t, self.sys_on = {}, 0.0, False
        self.next_t, self.voices = {}, []              # voices: [pcm(N,2), pos, gain]
        self.speech, self.speech_pri, self.pending = None, 9, {}
        self.volume, self.cache = 1.0, {}

    def wav(self, kind, f, d, az, el=0.0):
        """Continuous spatial position, -90 = hard left ... 0 = straight ahead ... +90 = hard right (interaural time + level difference + head shadow
        from nav/sound.py), quantised to 5 degrees for the cache."""
        az = int(round(max(-90.0, min(90.0, float(az))) / 5.0)) * 5
        el = int(round(max(-70.0, min(70.0, float(el))) / 10.0)) * 10
        key = (kind, int(f / 20), round(d, 2), az, el)
        if key not in self.cache:
            if len(self.cache) > 1500: self.cache.clear()
            pcm = spatial_pcm(f, d, az, kind, el)
            if abs(az) >= 45: pcm = pcm.copy(); pcm[:, 1 if az < 0 else 0] = 0.0          # hard side: the OTHER earbud is silent (clear left/right)
            self.cache[key] = pcm
        return self.cache[key]

    def beep(self, kind, az, urg, alarm, dist, now, el=0.0):
        f, d, k, per = params(kind, urg, alarm)
        gain = 0.40 / (1 + 0.12 * max(0.0, dist - 1.0))                       # distant cues quieter (guide 9.2)
        if kind == "obstacle":                                                 # distance code: pitch AND loudness: closer = higher and louder
            c = max(0.0, min(1.0, (1.0 - dist) / (1.0 - 0.4)))                 # 0 at 1.0 m ... 1 at 0.4 m (observed obstacle distances: 5-95 % = 0.49-0.92 m)
            f = 500.0 * 3.0 ** c                                               # 500 Hz ... 1500 Hz (log scale)
            gain = min(0.9, 0.30 / max(dist, 0.33))                           # loudness ~ 1/distance (0.30 at 1 m, 0.6 at 0.5 m)
        if kind == "system": gain = 0.5
        pcm = self.wav(k, f, d, az, el)
        if kind == "system":                                                   # triple pulse
            gap = np.zeros((int(0.05 * SR), 2), np.float32)
            pcm = np.concatenate([pcm, gap, pcm, gap, pcm])
        self.voices.append([pcm, 0, gain]); return per

    def set_speech(self, pcm, pri):
        self.speech, self.speech_pos, self.speech_pri = pcm, 0, pri

    def render(self, now):
        with self.lock:
            if now - self.cue_t > TTL: self.cues = {}                          # stale -> silence the hazard cues
            live = dict(self.cues)
            if self.sys_on: live["__system"] = {"kind": "system", "az": 0, "urg": 1, "alarm": False, "dist": 1}
            for k in list(self.next_t):
                if k not in live: del self.next_t[k]
            for k, c in live.items():
                if now >= self.next_t.get(k, 0):
                    per = self.beep(c["kind"], c["az"], c["urg"], c["alarm"], c.get("dist", 3), now, c.get("el", 0.0))
                    self.next_t[k] = now + per
            speaking = self.speech is not None
            out = np.zeros((CH, 2), np.float32); keep = []
            for v in self.voices:
                pcm, pos, g = v; n = min(CH, len(pcm) - pos)
                out[:n] += pcm[pos:pos + n] * g * (DUCK if speaking else 1.0); v[1] += n
                if v[1] < len(pcm): keep.append(v)
            self.voices = keep
            if speaking:
                n = min(CH, len(self.speech) - self.speech_pos)
                out[:n] += self.speech[self.speech_pos:self.speech_pos + n] * 0.9; self.speech_pos += n
                if self.speech_pos >= len(self.speech):
                    self.speech, self.speech_pri = None, 9
                    if self.pending:
                        pri = min(self.pending); pcm, t = self.pending.pop(pri); self.pending.clear()
                        if now - t < 2.0: self.set_speech(pcm, pri)
            return np.tanh(out * self.volume * 1.1) * 0.9                       # soft clipper


def synth(text):
    try:
        wav = subprocess.run(["espeak-ng", "-s", "175", "-v", "en-us", "--stdout", text], capture_output=True, timeout=10).stdout
        with wave.open(io.BytesIO(wav)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768; sr = w.getframerate()
        y = np.interp(np.arange(int(len(x) * SR / sr)) / (SR / sr), np.arange(len(x)), x).astype(np.float32)
        return np.stack([y, y], 1)
    except Exception as e:
        print("tts failed:", e, flush=True); return None


def control(eng):
    for line in sys.stdin:
        try:
            m = json.loads(line); op = m["op"]
            if op == "cues":
                with eng.lock: eng.cues = {c["id"]: c for c in m["cues"]}; eng.cue_t = time.monotonic()
            elif op == "system":
                with eng.lock: eng.sys_on = bool(m["on"])
            elif op == "volume":
                eng.volume = float(m["v"])
            elif op == "test":
                with eng.lock: eng.beep(m["kind"], m.get("az", 0), m.get("urg", 0.6), m.get("alarm", False), m.get("dist", 2), time.monotonic(), m.get("el", 0.0))
            elif op == "say":
                pcm = synth(m["text"]); pri = int(m.get("pri", 3))
                if pcm is None: continue
                print(f"[speak p{pri}] {m['text']}", flush=True)
                with eng.lock:
                    if eng.speech is None or pri < eng.speech_pri: eng.set_speech(pcm, pri)
                    else: eng.pending[pri] = (pcm, time.monotonic())
        except Exception as e:
            print("bad audio message:", repr(e), flush=True)
    os._exit(0)                                                                 # parent closed the pipe


def open_sink():
    try:
        sink = subprocess.Popen(["pw-cat", "-p", "--raw", "--rate", str(SR), "--channels", "2", "--format", "s16", "--latency", "40ms", "-"],
                                stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try: fcntl.fcntl(sink.stdin.fileno(), 1031, 4096)                       # tiny pipe => writes pace us to real time (low latency)
        except Exception: pass
        return sink
    except Exception as e:
        print("no pw-cat, audio disabled:", e, flush=True); return None


def main():
    eng = Engine()
    threading.Thread(target=control, args=(eng,), daemon=True).start()
    sink, t_next = open_sink(), time.monotonic()
    while True:
        pcm = eng.render(time.monotonic())
        data = (pcm * 32767).astype("<i2").tobytes()
        if sink is not None:
            try: sink.stdin.write(data); sink.stdin.flush()
            except (BrokenPipeError, ValueError):
                print("pw-cat died; reopening sink", flush=True); time.sleep(1); sink = open_sink()
        else:
            t_next += CH / SR; time.sleep(max(0, t_next - time.monotonic()))
            if time.monotonic() - t_next > 5: t_next = time.monotonic()


if __name__ == "__main__":
    main()
