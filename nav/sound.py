"""Spatial beeps (guide ch.9): ITD (Woodworth) + ILD + head-shadow. Returns stereo int16 WAV bytes for pw-play."""
import io, math, wave
import numpy as np

SR = 48000
HEAD_R, C = 0.0875, 343.0


def _tone(freq, dur, kind="beep", glide=0.0):
    t = np.arange(int(SR * dur)) / SR
    if kind == "chirp_down":   f = freq * (1 - 0.38 * t / dur); y = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.4 * np.sin(4 * np.pi * np.cumsum(f) / SR)
    elif kind == "chirp_up":   f = freq * (1 + 0.5 * t / dur);  y = np.sin(2 * np.pi * np.cumsum(f) / SR)
    elif kind == "warble":     y = np.sin(2 * np.pi * freq * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 28 * t))
    elif kind == "system":     y = sum(np.sin(2 * np.pi * freq * k * t) / k for k in (1, 2, 3))
    elif glide:                f = freq * (1 + glide * t / dur); y = np.sin(2 * np.pi * np.cumsum(f) / SR)      # vertical cue: rising / falling pitch
    else:                      y = np.sin(2 * np.pi * freq * t)
    env = np.minimum(1, np.minimum(t, dur - t) / 0.008)       # 8 ms fade in/out: no clicks
    return (y * env / max(1e-9, np.abs(y).max())).astype(np.float32)


EL_DEAD = 12.0          # |elevation| below this is "level with the camera": plain beep, no vertical colouring


def _elevation(mono, freq, dur, kind, el):
    """Vertical-position cues for one ear-independent (median-plane) signal. A generic synthetic substitute for pinna filtering, using the three cues
    that matter most: (1) pitch: higher when the object is above (+-2 semitones at +-45 deg), (2) brightness: an 'air' layer of band-limited noise that is
    bright (5-10 kHz) for above and dull (<2 kHz) for below, (3) the tone's own timbre gets a brighter / darker harmonic mix."""
    if abs(el) < EL_DEAD: return mono
    a = min(1.0, (abs(el) - EL_DEAD) / (45.0 - EL_DEAD))                       # 0..1 strength
    n = len(mono); rng = np.random.RandomState(7); spec = np.fft.rfft(rng.randn(n)); fr = np.fft.rfftfreq(n, 1.0 / SR)
    if el > 0: g = np.exp(-0.5 * (np.log2(np.maximum(fr, 1) / 7500.0) / 0.45) ** 2)                 # peak around 7.5 kHz
    else:      g = np.exp(-0.5 * (np.log2(np.maximum(fr, 1) / 700.0) / 0.9) ** 2) * (fr < 2500)      # dull low rumble-ish band
    air = np.fft.irfft(spec * g, n).astype(np.float32); air /= max(1e-9, float(np.abs(air).max()))
    t = np.arange(n) / SR; env = np.minimum(1, np.minimum(t, dur - t) / 0.008)
    if el > 0: tone = mono + 0.35 * a * _tone(freq * 2, dur, "beep")                                 # extra octave = brighter
    else:      tone = mono
    out = tone + (0.9 if el > 0 else 0.7) * a * air * env.astype(np.float32)
    return (out / max(1e-9, float(np.abs(out).max()))).astype(np.float32)


def spatial_pcm(freq=800, dur=0.15, azimuth_deg=0.0, kind="beep", elevation_deg=0.0):
    """Float32 stereo (N,2), unit amplitude. azimuth: 0 ahead, -90 full left, +90 full right (ITD + ILD + head shadow).
    elevation: 0 level, + above, - below (pitch, brightness and an air layer; see _elevation)."""
    freq = freq * 2 ** (max(-45.0, min(45.0, elevation_deg)) / 45.0 * 2.0 / 12.0) if abs(elevation_deg) >= EL_DEAD else freq
    a = min(1.0, max(0.0, (abs(elevation_deg) - EL_DEAD) / (45.0 - EL_DEAD)))
    glide = math.copysign(0.14 * a, elevation_deg) if kind == "beep" else 0.0          # beeps glide up (above) / down (below); other kinds keep their own contour
    mono = _elevation(_tone(freq, dur, kind, glide), freq, dur, kind, elevation_deg)
    th = math.radians(max(-90, min(90, azimuth_deg))); s = abs(math.sin(th))
    delay = int(round(HEAD_R / C * (abs(th) + s) * SR))
    k = np.exp(-np.arange(48) / 12.0); far = np.convolve(mono, k / k.sum(), "same") if s > 0.05 else mono
    far = np.concatenate([np.zeros(delay, np.float32), far])[:len(mono)] * (10 ** (-7 * s / 20))
    left, right = (far, mono) if th > 0 else (mono, far)
    return np.stack([left, right], 1).astype(np.float32)


def spatial_wav(freq=800, dur=0.15, azimuth_deg=0.0, gain=0.6, kind="beep"):
    """azimuth: 0 ahead, -90 full left, +90 full right."""
    mono = _tone(freq, dur, kind) * gain
    th = math.radians(max(-90, min(90, azimuth_deg))); s = abs(math.sin(th))
    delay = int(round(HEAD_R / C * (abs(th) + s) * SR))                    # Woodworth ITD, far ear delayed
    far_gain = 10 ** (-7 * s / 20)                                           # ILD
    far = np.convolve(mono, np.exp(-np.arange(48) / 12.0) / np.exp(-np.arange(48) / 12.0).sum(), "same") if s > 0.05 else mono
    far = np.concatenate([np.zeros(delay, np.float32), far])[:len(mono)] * far_gain
    left, right = (far, mono) if th > 0 else (mono, far)                     # source on right -> left ear is the far ear
    st = np.tanh(np.stack([left, right], 1) * 1.2) * 0.85                    # soft clip
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((st * 32767).astype("<i2").tobytes())
    return buf.getvalue()
