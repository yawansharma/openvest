"""Speech client: talks to nav/speech_daemon.py (a separate process started EARLY, before the NPU/cameras)."""
import os, sys, json, subprocess, time, collections


class Speaker:
    def __init__(self, log=None):
        self.log = log
        self.history = collections.deque(maxlen=30)
        self.proc = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), "speech_daemon.py")],
                                     stdin=subprocess.PIPE, text=True, bufsize=1)

    def say(self, text, priority=3, key=None):
        self.history.append((time.strftime("%H:%M:%S"), text))
        try:
            self.proc.stdin.write(json.dumps({"p": priority, "t": text}) + "\n"); self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            # NEVER respawn here: forking after the Hailo NPU is initialised hangs the NPU.
            # Exit so systemd restarts the whole service cleanly (speech helper is started first on boot).
            if self.log: self.log("speech helper died; exiting for a clean restart")
            os._exit(3)
