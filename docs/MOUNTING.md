# Mounting / tuning the vest
Edit `nav/hazards.py`:
- `CAM_HEIGHT_M` camera height above ground (default 1.3 m chest).
- `PITCH_DOWN_DEG` camera tilt below horizontal. If the floor is reported as an obstacle, increase it;
  if low obstacles are missed, decrease. Check live at http://raspberrypi.local:8080 (zone distances, top-left).
- `STOP_DIST` 1.0 m, `WARN_DIST` 2.2 m, `SIDE_DIST` 0.9 m alert thresholds.
Audio: set `AUDIO_DEVICE` (ALSA name from `aplay -l`, e.g. plughw:2,0) in the nav.service Environment line.
Only HDMI audio exists on a bare Pi 5: use a USB sound card or a Bluetooth headset.

## Floor hazards (steps, stairs, drop-offs) - needs a downward tilt + levelling
1. Tilt the cameras down about 15-20 degrees. At 1.3 m height and 0 deg tilt the lowest image row sees the floor only ~2.8 m ahead, so a kerb
   or step closer than that is invisible. At 18 deg the floor is visible from ~1.4 m.
2. Wear the vest as normal, stand on a flat, clear, textured floor (a plain glossy floor gives no stereo depth), hold still,
   then open http://raspberrypi.local:8080/level . The vest says "Levelled. Camera tilt N degrees, height H meters" and saves nav/mount.json.
3. Floor alerts stay OFF until a levelling has been saved. Re-level whenever the mounting changes.
4. Tolerance: about +-2 degrees of tilt error (synthetic test). Leaning forward/back while walking changes the tilt - expect some false alarms.
