# Waveshare IMX219-83 stereo camera (from waveshare.com product page)
- Sensor: Sony IMX219, 1/4", 3280x2464 per camera, pixel pitch 1.12 um (IMX219 datasheet value)
- Baseline: 60 mm
- Focal length: 2.6 mm, aperture F2.4
- FOV: 83 deg diagonal / 73 deg horizontal / 50 deg vertical
- Distortion: < 1%
## Derived initial guesses (used only to seed/sanity-check calibration)
- fx ~ 2.6mm / 1.12um = ~2321 px @3280x2464 ; ~1161 px @1640x1232
- Expected calibrated baseline |T| ~ 60 mm
- Depth Z = fx*B/d ; at 1640x1232, 1px disparity ~ 1161*0.06 = ~70 m*px => Z=2m -> d~35px
