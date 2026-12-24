# FAQ

**Can a blind person use this today?**
No. It is a research prototype that has never been tested with blind users. It must not replace a cane or a guide dog. See [SAFETY.md](../SAFETY.md).

**Why stereo cameras and not LiDAR or ultrasound?**
Cameras are cheap, light and low power, give a dense picture, and the same cameras can later feed object recognition. LiDAR and ultrasound are reasonable alternatives and a good contribution to compare. Stereo's weak spots are textureless surfaces, glare and a short baseline: at 10 m, 6 cm of baseline gives only about 3 pixels of disparity.

**Why beeps instead of speech?**
Speech is slow and tiring. A short beep carries direction (which ear) and distance (pitch and loudness) in a fraction of a second, and silence carries "clear". Speech is kept for system messages such as "Vision lost".

**Why does the vest beep only for things within 1 m?**
The lane is 1.2 m wide and 1 m long on purpose, to keep alerts rare. At walking speed that is only one to two seconds of warning, which is a known limit. The range can be changed live (`/wedge`) but has not been studied.

**Is RAFT-Stereo running on the vest?**
Not by default any more. It was the depth source from 2026-12-18; since 2026-12-23 the vest starts with Depth Pro 2 Small on the Hailo-8 (`DP2_START=1`), and a dashboard button switches back to RAFT (about 2 frames per second). See [PIPELINE.md §38](PIPELINE.md).

**Which depth model is best?**
We do not know. There is no trustworthy ground truth. See [EVALUATION.md](EVALUATION.md) for what the numbers can and cannot say.

**What are TP, FP, FN on the review page?**
They are about agreement with a person's marks. A frame where RAFT sounds starts as TP. If a person marks it "prediction wrong" it becomes FP. A silent frame marked wrong is FN. They are not accuracy figures.

**Why is the left edge of the picture ignored?**
A point near the left edge has its matching point outside the right image, so the network guesses and usually guesses "near". See [the edge fix](EVALUATION.md#the-left-edge-blind-strip).

**Can I use other cameras?**
Yes, but you must recalibrate (`/calibrate`) and check the baseline, focal length and the left/right order. Rows of left and right pictures must line up after rectification.

**Do I need the Hailo chip?**
The geometric obstacle path (stereo depth → cues → beeps) does not. The object labels and the optional neural depth check do.

**It is quiet and nothing happens.**
Check `systemctl is-active nav`, that the earbuds are connected (`bluetoothctl connect <mac>`; they do not reconnect after a reboot), and the dashboard at `:8080`. If vision is lost the vest should speak.

**The Pi reboots under load.**
Probably the power supply. Use a good 5 V / 5 A supply ([POWER.md](POWER.md)).

**Where are the recordings?**
Not in the repository: they contain people and places. You record your own.

**What license is it under?**
None yet. See the [README](../README.md#license).
