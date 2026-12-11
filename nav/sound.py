"""Spatial beeps (guide ch.9): ITD (Woodworth) + ILD + head-shadow. Returns stereo int16 WAV bytes for pw-play."""
import io, math, wave
import numpy as np

SR = 48000
HEAD_R, C = 0.0875, 343.0


def _tone(freq, dur, kind="beep"):
    t = np.arange(int(SR * dur)) / SR
    if kind == "chirp_down":   f = freq * (1 - 0.38 * t / dur); y = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.4 * np.sin(4 * np.pi * np.cumsum(f) / SR)
    elif kind == "chirp_up":   f = freq * (1 + 0.5 * t / dur);  y = np.sin(2 * np.pi * np.cumsum(f) / SR)
    elif kind == "warble":     y = np.sin(2 * np.pi * freq * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 28 * t))
    elif kind == "system":     y = sum(np.sin(2 * np.pi * freq * k * t) / k for k in (1, 2, 3))
    else:                      y = np.sin(2 * np.pi * freq * t)
    env = np.minimum(1, np.minimum(t, dur - t) / 0.008)       # 8 ms fade in/out: no clicks
    return (y * env / max(1e-9, np.abs(y).max())).astype(np.float32)


def spatial_pcm(freq=800, dur=0.15, azimuth_deg=0.0, kind="beep"):
    """Float32 stereo (N,2), unit amplitude. azimuth: 0 ahead, -90 full left, +90 full right (ITD + ILD + head shadow)."""
    mono = _tone(freq, dur, kind)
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
