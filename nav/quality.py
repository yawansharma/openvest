"""Frame-quality gate: a motion-blurred frame gives stereo garbage (phantom 'obstacles' on smooth smears), so it must not produce hazard cues.
Sharpness = variance of the Laplacian of the left lores image (656x492 grey).  A frame is blurred when it is BOTH absolutely soft (< ABS) AND clearly
softer than the recent frames (< REL x the median of the previous N frames): the second test keeps a blank wall (low texture but steady) from silencing the vest.
Measured on the 32 recordings (11k frames): sharpness median 35, 10 % of frames < 14.6; hand-picked blur frames 8.6-11.7, real-object frames 16-45."""
import os, collections
import numpy as np, cv2

ABS = float(os.environ.get("BLUR_ABS", 15.0)); REL = float(os.environ.get("BLUR_REL", 0.85)); N = 8
GX2 = float(os.environ.get('BLUR_GX2', 10.5))
HOLD = int(os.environ.get('BLUR_HOLD', 2))   # max frames a NEW cue is held back during a turn-smear (0 = off)
GX = float(os.environ.get('BLUR_GX', 9.0)); GY = float(os.environ.get('BLUR_GY', 9.0))   # mean |Sobel| of the 656x492 grey image: blur frames gx 4.5-8.4, sharp 9.3-15.6; a blank wall has gy < 9 so is not gated


class BlurGate:
    def __init__(self): self.h = collections.deque(maxlen=N); self.motion = False; self.run = 0; self.prev = []

    def update(self, bgr):
        """-> (is_blurred, sharpness).  bgr: the 656x492 lores left frame."""
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        v = float(cv2.Laplacian(g, cv2.CV_32F).var())
        gx = float(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)).mean()); gy = float(np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())
        self.motion = (gx < GX and gy > GY) or (gx < GX2 and gx < 0.55 * gy)     # horizontal motion blur (camera turning): vertical edges vanish while the scene still has texture. The SAME flag drives the review page and the live vest (a frame hidden in review is never judged live). Known cost: on 185536_walk every frame of the one real obstacle is smeared, so it is missed
        med = float(np.median(self.h)) if len(self.h) >= 3 else None
        blurred = (v < ABS and (med is None or v < REL * med)) or self.motion; self.h.append(v); return blurred, v

    def hold(self, raw):
        """Call after update() with this frame's cues. While the image is smeared by a turn, only cues the vest was ALREADY reporting (same zone, within 0.3 m
        of the last sharp frame's cue) pass; new ones wait for the image to sharpen, but for at most HOLD frames, so a real obstacle is delayed, never hidden."""
        self.run = self.run + 1 if self.motion else 0
        if self.motion and self.run <= HOLD:
            return [c for c in raw if any(p["zone"] == c["zone"] and abs(p["dist"] - c["dist"]) < 0.3 for p in self.prev)]
        self.prev = raw; return raw
