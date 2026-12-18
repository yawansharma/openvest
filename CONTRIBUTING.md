# Contributing to OpenVest

Thank you for wanting to help. This is a research prototype for an assistive device, so the most valuable contributions are **evidence** and **people's experience**, not only code.

## Where help is most useful

| Area | Examples |
|---|---|
| **Lived experience** | Blind and low-vision people, orientation and mobility instructors: what would you want to hear, and when? What would make you stop trusting it? |
| **A real accuracy test** | A tape-measure rig and protocol: obstacles at 0.5 / 1 / 2 / 3 m, different heights, different light. See [EVALUATION.md](docs/EVALUATION.md). |
| **Labelling** | Better tools for labelling every frame of a walk, and a labelled public data set (with consent and faces removed). |
| **Audio** | Listening studies, alternatives to the three-stop direction code, better height cues. |
| **Speed** | Higher live frame rate on the Pi 5 (target: 10+ fps at full quality), lower latency. |
| **Depth** | Faster or better stereo; getting a dense network to run on the Hailo-8. |
| **Hardware** | Synchronised or global-shutter cameras, an IMU, a better mount and power pack. |
| **Docs** | Anything that was unclear when you tried to build it. |

## Ground rules

1. **No accuracy claims without ground truth.** Report counts and differences between methods, and say what the reference is. Say "how it looks", not "it is 95 % accurate", unless you measured against tape-measured distances.
2. **Do not break the fail-loud behaviour.** A change must not make the vest quieter in a way the wearer is not told about. Describe in your pull request what happens when your new code fails.
3. **Do not edit `nav/depth.py` casually.** Its checksum versions the offline depth caches. If you must change it, say so in the pull request.
4. **Privacy.** Recordings contain people and places. Do not commit recordings, calibration of private rigs, logs, addresses, device names or MAC addresses, or model binaries. `.gitignore` already excludes `captures/`, `nav/mount.json`, `*.log`, `models/*.hef`.
5. **Prefer replayable evidence.** If you change detection or sound decisions, show the effect on recorded walks (frames that gained or lost a beep, with a picture of a few of each).

## Getting set up

- A Raspberry Pi 5 with the hardware in [docs/HARDWARE.md](docs/HARDWARE.md), set up with [docs/SETUP.md](docs/SETUP.md).
- Or, for the offline lab only, any Linux machine with Python 3, NumPy, OpenCV and ffmpeg and a few recorded walks: [docs/OFFLINE_TOOLS.md](docs/OFFLINE_TOOLS.md).

Quick checks before a pull request:

```bash
python3 -m compileall -q nav tools            # syntax check
sudo systemctl stop nav && python3 -m nav.selftest ; sudo systemctl start nav   # on the vest
```

## Pull requests

- Keep each pull request about one thing.
- Explain **why** in plain words, what you measured, and what you did *not* test.
- Add a line to [CHANGELOG.md](CHANGELOG.md) for behaviour changes, and update [docs/PIPELINE.md](docs/PIPELINE.md) if a stage or a parameter changes.
- Use plain words in docs. Explain a term the first time you use it.

## Reporting bugs

Open an issue with: what you expected, what happened, the walk and frame number if you have one, and the output of `systemctl status nav` or `journalctl -u nav` if it is about the live vest. Safety problems: see [SAFETY.md](SAFETY.md).

## Code of conduct

Be kind and assume good faith. Disability is not a topic for jokes here. Disagree about the work, not about people. Maintainers may remove comments or contributions that make the project unwelcoming.

## License

No license has been chosen yet (see [README](README.md#license)). By contributing you agree your contribution can be released under the license the maintainers later choose for this project.
