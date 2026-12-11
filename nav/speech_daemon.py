"""Speech helper process: reads JSON lines {"p":priority,"t":text} on stdin, speaks with espeak-ng (priority interrupt).
Runs as a SEPARATE small process on purpose: forking the main process after the Hailo NPU is mapped hangs the NPU."""
import os, sys, json, signal, subprocess, threading, time, collections


class Speaker:
    def __init__(self, log=print, rate=175):
        self.rate, self.log = rate, log
        self.dev = os.environ.get("AUDIO_DEVICE", "")
        self.lock = threading.Lock()
        self.proc, self.cur_pri, self.pending = None, 99, {}
        threading.Thread(target=self._worker, daemon=True).start()

    def say(self, text, priority=3, key=None):
        now = time.time()
        with self.lock:
            busy = self.proc is not None and self.proc.poll() is None
            if busy and priority < self.cur_pri:
                try: os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)   # urgent message interrupts
                except ProcessLookupError: pass
                busy = False
            if busy:
                self.pending[priority] = (text, now)    # newest message per priority waits
                return
            self._start(text, priority)

    def _start(self, text, priority):
        if self.log: self.log(f"[speak p{priority}] {text}")
        cmd = f'espeak-ng -s {self.rate} -v en-us --stdout "{text}" | pw-play {"--target " + self.dev + " " if self.dev else ""}-'
        self.proc = subprocess.Popen(cmd, shell=True, stderr=subprocess.DEVNULL, preexec_fn=os.setsid)
        self.cur_pri = priority

    def _worker(self):
        while True:
            time.sleep(0.1)
            with self.lock:
                if (self.proc is None or self.proc.poll() is not None) and self.pending:
                    pri = min(self.pending); text, t = self.pending.pop(pri)
                    self.pending.clear()
                    if time.time() - t < 2.0: self._start(text, pri)


if __name__ == "__main__":
    sp = Speaker(log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
    for line in sys.stdin:
        try:
            m = json.loads(line); sp.say(m["t"], m.get("p", 3))
        except Exception as e:
            print("bad speech message:", e, flush=True)
