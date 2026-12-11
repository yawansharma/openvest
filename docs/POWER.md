# Power profile (Pi 5 PMIC readings, 5.07 V input), 2026-12-11
Tool: `python3 tools/pmic_sample.py SECONDS label` (sums V*I over all PMIC rails).
| State | Mean | Peak | CPU |
|---|---|---|---|
| Idle (nav off) | 2.05 W | 2.5 W | 1% |
| 2 cameras only | 2.49 W | 3.1 W | 3% |
| NPU stress test only (310 FPS, hailortcli) | 3.85 W | 4.8 W | 40% |
| FULL nav (cameras + NPU + stereo + speech) | 4.92 W | 6.8 W | 54% |
NOT in these numbers: the Hailo HAT's own draw (3V3_SYS rail did not move under NPU load, so the HAT is fed from the 5 V header), cooler fan,
Bluetooth earbuds, USB devices, PMIC conversion loss. Estimated real 5 V input for the full vest: ~6.5-7.5 W = ~1.3-1.5 A (measure with a USB-C power meter).
Battery sizing: 4 h x 7 W = 28 Wh -> ~10,000 mAh 3.7 V Li-ion pack behind an efficient 5 V/3 A converter (~85%) gives ~4.4 h.
