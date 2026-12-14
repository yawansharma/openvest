"""Client for nav/audio_daemon.py (a separate process started EARLY, before the NPU/cameras)."""
import os, sys, json, subprocess, time, collections


class Speaker:
    def __init__(self, log=None):
        self.log = log
        self.history = collections.deque(maxlen=30)
        self.proc = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), "audio_daemon.py")],
                                     stdin=subprocess.PIPE, text=True, bufsize=1)

    def _send(self, msg):
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n"); self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            # NEVER respawn here: forking after the Hailo NPU is initialised hangs the NPU.
            # Exit so systemd restarts the whole service cleanly (the audio helper is started first on boot).
            if self.log: self.log("audio helper died; exiting for a clean restart")
            os._exit(3)

    def say(self, text, priority=3, key=None):
        self.history.append((time.strftime("%H:%M:%S"), text)); self._send({"op": "say", "text": text, "pri": priority})

    def set_cues(self, cues): self._send({"op": "cues", "cues": cues})
    def set_system(self, on): self._send({"op": "system", "on": bool(on)})
    def set_volume(self, v): self._send({"op": "volume", "v": v})
    def test(self, kind, az=0, urg=0.6, alarm=False, el=0): self._send({"op": "test", "kind": kind, "az": az, "el": el, "urg": urg, "alarm": alarm})
