# Roadmap

Nothing here is promised or scheduled. It is the honest list of what is missing, in the order we think matters most. Items marked **needs a decision** are waiting for the maintainers.

## 1. Evidence (before anything else)

- [ ] **Tape-measure test**: obstacles at 0.5 / 1 / 2 / 3 m, several heights and lighting conditions, recorded with the vest. This is the only way to get real accuracy numbers ([EVALUATION.md](EVALUATION.md)).
- [ ] **Label a few walks completely**, with a tool that makes it quick, so methods can be compared against something better than each other.
- [ ] **Paired exposure-cap walks** (cap off / cap on, same route, 4–8 pairs) to learn whether the cap really reduces blur.
- [ ] **Listen**: judge the sound design on the real earbuds, then with blind and low-vision testers and orientation and mobility instructors.

## 2. Make the live path fast enough to walk with

- [ ] **Frame rate and latency** (**needs a decision**): full-size matching is about 5.5 fps; half-size is 10–12 fps. Target more than 10 fps at full quality.
- [ ] Pair left and right frames by sensor timestamp instead of reading the cameras one after the other (about 66 ms apart today).
- [ ] Short-range second pass to cover the blind zone under 0.41 m.

## 3. Reduce false alarms and misses

- [ ] Far trees, glare and motion blur make stereo read far things as near.
- [ ] Look into the four marked frames that the left-edge fix did not change (see [EVALUATION.md](EVALUATION.md)).
- [ ] A dense depth network on the Hailo-8 (RAFT-Stereo runs at 2–3.6 fps today; the Fast-FoundationStereo port was stopped, see [PIPELINE.md §22–§23](PIPELINE.md#22-raft-stereo-on-the-hailo-8-experiment-not-in-the-live-service)).
- [ ] Optional: hold the last sharp depth map for a few blurred frames (demonstrated offline only).

## 4. Hardware

- [ ] A power supply or battery pack that does not sag (see [POWER.md](POWER.md)).
- [ ] An IMU (body pitch changes the tilt the geometry assumes) and/or global-shutter, hardware-synchronised cameras.
- [ ] Earbuds that reconnect after a reboot.
- [ ] A comfortable, repeatable vest mount.

## 5. Project

- [ ] **Choose a license** (**needs a decision**).
- [ ] A public, consented, face-free data set of walks.
- [ ] Continuous integration that at least compiles the code and runs the replay on a tiny sample walk.
