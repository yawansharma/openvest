# Sound design

<img src="media/sound_design.png" alt="Pitch and loudness against distance; direction rendering" width="900">

Code: `nav/audio_daemon.py` (what to play and when), `nav/sound.py` (how a beep is synthesised), `nav/arbiter.py` (which cue wins, which side it is on).

> **Not yet judged by ear.** The design below follows what is known about spatial hearing and was fitted to distances in recorded walks. It has not been tested with blind users or with the actual earbuds. Treat every number as a starting point.

## The rule in one sentence

**Where the beep is tells you which way; how high and loud it is tells you how close.**

## Distance: pitch and loudness

For an obstacle beep at distance `d` metres:

```
c      = clamp((1 − d) / 0.6, 0, 1)       # 0 at 1.0 m, 1 at 0.4 m
pitch  = 500 Hz × 3^c                      # 500 Hz ... 1500 Hz, logarithmic
gain   = min(0.9, 0.30 / max(d, 0.33))     # louder as it gets closer
```

| Distance | Pitch | Gain |
|---|---|---|
| 1.0 m (edge of the lane) | 500 Hz | 0.30 |
| 0.7 m | 866 Hz | 0.43 |
| 0.5 m | 1249 Hz | 0.60 |
| 0.4 m or closer | 1500 Hz | 0.75 → 0.9 |

The range was fitted to recorded obstacles: 5–95 % of their distances were 0.49–0.92 m. Beeps also repeat faster when the obstacle is more urgent, and an *alarm* (very close) repeats 30 % faster.

## Direction: three stops

The arbiter snaps the bearing to **left earbud only**, **both earbuds**, or **right earbud only** (±8° is "ahead", with 2.5° hysteresis so a bearing on the boundary does not flicker). An earlier, continuous pan was hard to tell apart left from right and was replaced; on three left-obstacle walks the old wide centre band sent 72 % of left-side sounds to both ears.

The engine can render any angle with a head model (interaural time difference after Woodworth with a head radius of 8.75 cm, a level difference up to 7 dB, and a head-shadow low-pass), shown in the middle plot above. The live vest uses its three stops.

## Height

Objects well above or below camera height change the **timbre**, not the pitch (pitch is reserved for distance): above adds an octave partial and a bright noise layer around 7.5 kHz; below adds a dull layer under 2.5 kHz. This is a synthetic stand-in for ear-shape filtering, not a measured HRTF, and earbud height perception is weak and personal. Treat it as a learnable code.

## Other sounds

| Kind | Sound |
|---|---|
| obstacle | 0.10 s beep, distance code above |
| steer | 0.09 s beep panned toward the free side (guidance, off by default) |
| stop | 450 Hz warble, 0.2 s, no free side |
| drop | downward chirp |
| overhead | upward chirp |
| moving | warble |
| system fault | 300 Hz harmonic tone as a **triple pulse** every 1.2 s while the fault lasts |

Speech (`espeak-ng`) is used for system messages such as "Vision lost. Use caution". Beeps duck to 35 % while speaking.

## Safety properties of the audio path

- Cues **expire after 0.8 s** if the main process stops updating them.
- Beeps are suppressed while the lens is covered (the depth would be junk) and the system pulse plays instead.
- Bluetooth adds 100–250 ms on top of the 40 ms Pi-side stream latency; at a walking pace that is real distance.

## Try it

```bash
curl "http://<pi-address>:8080/test?kind=obstacle&az=-90&el=0"    # a beep in the left ear
```

`az` is −90 (left) … 0 … +90 (right), `el` is the vertical angle in degrees. To hear a whole walk, render it with `tools/make_walk_videos.py` (see [OFFLINE_TOOLS.md](OFFLINE_TOOLS.md)); the audio track comes from the same engine.
