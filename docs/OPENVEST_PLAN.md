# OpenVest build guide -> our status
Source: https://github.com/yawansharma/openvest (OpenVest_Build_Guide.pdf, 68 pp). The repo contains ONLY the PDF (no reference code), so
the guide's plan is applied to our own implementation in `nav/`. Hardware differs from the guide: Hailo-8 (not 8L), IMX219 colour stereo
(60 mm baseline, not OV9281 / 100 mm), no GNSS, no IMU, no microphone.

## Ch.15 Bring-up
| Task | Status |
|---|---|
| 15.1 Prepare board (cooler, HAT, 2 cameras, OS) | DONE (cameras forced via dtoverlay; Hailo driver patched for kernel 6.18) |
| 15.2 Install software | DONE (scripts/00-06) |
| 15.3 Self-test | DONE: `sudo systemctl stop nav; python3 -m nav.selftest` (GNSS/IMU skipped) |
| 15.4 Mount, measure, configure (height, pitch, noise_k) | PARTIAL: self-levelling via /level implemented; noise_k=0.015 set; must be done on the worn vest |
| 15.5 Mono-sensor caveat | N/A (colour IMX219) |
| 15.6 Stereo calibration | DONE (RMS 0.51 px, baseline 59.7 mm); weak coverage of image edges, recapture advised |
| 15.7 Hailo model | DONE (yolov8s_h8.hef, 15 ms) |
| 15.8 First run checks | PARTIAL: vision-lost <0.5 s verified (fake blind). TODO on hardware: silence standing still outdoors, box at 3 m, audio disconnect recovery |
| 15.9 Autostart + time to first message | Service installed; reboot test + boot-to-first-speech timing PENDING (user reboot) |

## 13.1 Ten fixes before any field test
1 cane/legs/body in view: NOT DONE (needs real wear data) | 2 glare/valid-pixel fraction to watchdog: DONE (valid_frac + "Depth unreliable")
3 thin poles: NOT DONE (limit documented) | 4 crowds: PARTIAL (max 2 object callouts) | 5 pavement encroachment/drains: NOT DONE (local data)
6 GNSS canyons: N/A (no GNSS) | 7 audio masking: NOT DONE (no mic) | 8 thermal watchdog: DONE (80 C, undervolt, low fps)
9 crossings: policy = never certify | 10 over-trust: training/messaging (startup message states vest does not replace cane - TODO)

## Perception/Audio chapters
6.3 noise-aware thresholds DONE | 6.5 drop-off statistics DONE (simplified) | 6.7 free-space profile TODO | 7 tracking + time-to-collision TODO
9 arbiter + spatial sonification: DONE in software (nav/arbiter.py, nav/audio_daemon.py); needs listening tests with real users/bone-conduction headset; route beacon N/A; moving-object cue needs ch.7 tracking | 10-12 GNSS/OSM routing/fusion: BLOCKED (needs GNSS+IMU hardware, destination entry, Google Maps key decision)
16 measurement (latency) TODO | 17 staged user trials: HUMAN process (O&M specialist, consent) - not automatable
