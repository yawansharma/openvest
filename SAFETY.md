# Safety

OpenVest is an **unfinished research prototype** for a wearable obstacle-warning aid. Please read this whole page before you wear, build, demonstrate or write about it.

## What this is not

- **Not a replacement for a white cane or a guide dog.** Use those as you normally would. Do not walk near traffic, stairs, platforms or water relying on OpenVest.
- **Not a medical or mobility device.** It has no certification and no clinical testing.
- **Not tested with blind or low-vision users.** The design is based on reading and on recorded walks. No result here is about how well a person can use it.
- **Not validated by ear.** The sounds have never been judged by users on the real earbuds.

## Known ways it can fail

| Failure | What happens | Mitigation today |
|---|---|---|
| Glass, blank walls, dark or glossy floors | No stereo depth, so nothing to warn about | The watchdog warns only if fewer than 4 % of pixels have depth; a window in a full view can still be silent. |
| Motion blur, dim light | False alarms and misses | Exposure cap option (16 ms); blur gate in the live vest. Not proven to be enough. |
| Far trees, glare | Far things read as near: false alarms | Open problem. |
| Very close objects (< 0.41 m) | Not matched, so no beep | Not covered. |
| Objects at head height | Seen by the camera only if inside its view and the lane | Elevation timbre cue exists; untested with users. |
| Warning delay: slow frames (RAFT about 2 fps) and Bluetooth delay (100–250 ms) | Short warning time at walking pace at 1 m range | Depth Pro 2 is much faster; end-to-end delay with it has not been reported here. |
| Depth Pro 2 (one camera) misreads a scene | Rare frames are badly wrong: false alarms or missed obstacles | Open problem. Not yet tested on a walk or against true distances. |
| The AI chip fails | On 2026-12-22 the vest froze **silently**: the watchdog is a thread in the same process | **Open problem.** A monitor in a separate process is proposed, not built. |
| Weak power supply | Undervoltage, throttling, reboots | The watchdog warns; use a proper supply. |
| Earbuds not reconnected after reboot | No audio | Reconnect manually. |

## Principles the code tries to follow

1. **Fail loudly.** If vision, depth, power, temperature, frame rate or a helper process fails, the wearer is told, by speech and a repeating pulse.
2. **Silence has one meaning**: "I can see, and nothing is in your way".
3. **A stale warning is worse than none.** Cues expire 0.8 s after the last update.
4. **A wrong correction should cause a false alarm, not hide an obstacle.**

If you find a way for the system to be quiet when it should not be, that is a **high-priority bug**. Please report it (see below).

## Reporting a safety problem

Open an issue with the label `safety` on the repository. If you would rather not post it publicly, say so in a short issue titled "safety contact request" without details, and a maintainer will arrange a private way to receive it. Please include the walk or frame if you have one, but **remove faces and other identifying material** from anything you attach.

## If you want to try it yourself

- Start indoors, in a known, clear space, **with a sighted helper**.
- Treat every beep and every silence as a claim to be checked, not as information to trust.
- Do not give the vest to someone who might rely on it.
