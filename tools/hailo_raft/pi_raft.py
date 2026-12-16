"""RAFT-Stereo on the Hailo-8 (three compiled pieces) + numpy on the CPU, for the Raspberry Pi.  Needs only hailo_platform, numpy, cv2.
usage (benchmark / check):  pi_raft.py <hef_dir> <walk_dir> <frame ids...>      env: ITERS (default 7), NOHAILO_CHECK=1 prints stream names only
NOT part of the live nav service.  The vest's chip is shared: stop nav (or give it the same VDevice) before running."""
import os, sys, time, json, threading, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cpu_parts import corr_pyramid, lookup_fast as lookup, upsample_fast
from hailo_platform import (HEF, VDevice, HailoSchedulingAlgorithm, HailoStreamInterface, ConfigureParams, InputVStreamParams, OutputVStreamParams, InferVStreams, FormatType)


class Piece:
    def __init__(self, vd, path, in_fmt, u8=()):
        self.hef = HEF(path); self.ng = vd.configure(self.hef, ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe))[0]
        self.inp = InputVStreamParams.make(self.ng, format_type=in_fmt); self.out = OutputVStreamParams.make(self.ng, format_type=FormatType.FLOAT32)
        self.q = {}      # streams that take already-quantised uint8: name -> (scale, zero point)
        for i in self.hef.get_input_vstream_infos():
            if i.name.split("/")[-1] in u8: self.inp[i.name].user_buffer_format.type = FormatType.UINT8; self.q[i.name] = (i.quant_info.qp_scale, i.quant_info.qp_zp)
        self.ins = {i.name: tuple(i.shape) for i in self.hef.get_input_vstream_infos()}; self.outs = {o.name: tuple(o.shape) for o in self.hef.get_output_vstream_infos()}
        self.pipe = InferVStreams(self.ng, self.inp, self.out); self.pipe.__enter__()
    def quant(self, name, x): sc, zp = self.q[name]; return np.clip(np.rint(x / sc + zp), 0, 255).astype(np.uint8)
    def __call__(self, d): return self.pipe.infer(d)
    def close(self): self.pipe.__exit__(None, None, None)


def by_shape(named, shape):
    hit = [k for k, v in named.items() if tuple(v.shape[1:]) == tuple(shape)]
    assert len(hit) == 1, (shape, [(k, v.shape) for k, v in named.items()]); return named[hit[0]]


class HailoRaft:
    """iters-1 iterations use the step without the mask head (if raft_stepnm.hef exists), the last one the full step."""
    def __init__(self, hef_dir, iters=7):
        p = VDevice.create_params(); p.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN; self.vd = VDevice(p); self.iters = iters
        self.encl = Piece(self.vd, hef_dir + "/raft_encl.hef", FormatType.UINT8); self.encr = Piece(self.vd, hef_dir + "/raft_encr.hef", FormatType.UINT8)
        u8 = ("input_layer3", "input_layer4") if os.environ.get("U8Z", "1") == "1" else ()          # the two big context tensors never change during the iterations: quantise once per frame
        self.step = Piece(self.vd, hef_dir + "/raft_step.hef", FormatType.FLOAT32, u8); self.t = {}; self.dump = None   # dump = {} to record tensors for checking against float
        nm = hef_dir + "/raft_stepnm.hef"; self.stepnm = Piece(self.vd, nm, FormatType.FLOAT32, u8) if os.path.exists(nm) and os.environ.get("NOMASK", "1") == "1" else None
        self.lock = threading.Lock()
    def _add(self, k, dt):
        with self.lock: self.t[k] = self.t.get(k, 0) + dt
    def encode(self, left_rgb, right_rgb):
        """stage 1: two encoders on the chip + correlation pyramid on the CPU"""
        t0 = time.perf_counter(); a = self.encl({list(self.encl.ins)[0]: left_rgb[None]}); b = self.encr({list(self.encr.ins)[0]: right_rgb[None]}); t1 = time.perf_counter(); self._add("encoders", t1 - t0)
        n0 = by_shape(a, (56, 84, 128)); n1 = by_shape(a, (28, 42, 128)); z0 = by_shape(a, (56, 84, 384)); z1 = by_shape(a, (28, 42, 384)); f1 = by_shape(a, (56, 84, 256))[0]; f2 = list(b.values())[0][0]
        pyr = corr_pyramid(f1.transpose(2, 0, 1), f2.transpose(2, 0, 1))
        if self.dump is not None: self.dump.update(n0=n0[0], n1=n1[0], z0=z0[0], z1=z1[0], f1=f1, f2=f2)
        names = {tuple(v): k for k, v in self.step.ins.items()}; zq = names[(56, 84, 384)], names[(28, 42, 384)]
        if self.step.q: z0 = self.step.quant(zq[0], z0); z1 = self.step.quant(zq[1], z1)
        self._add("corr", time.perf_counter() - t1); return dict(n0=n0, n1=n1, z0=z0, z1=z1, pyr=pyr)
    def iterate(self, st):
        """stage 2: the GRU iterations (chip) with the correlation lookup (CPU) in between. -> (flow, mask)"""
        n0, n1, z0, z1, pyr = st["n0"], st["n1"], st["z0"], st["z1"], st["pyr"]; H, W = 56, 84; x0 = np.tile(np.arange(W, dtype=np.float32), (H, 1)); flow = np.zeros((H, W), np.float32)
        names = {tuple(v): k for k, v in self.step.ins.items()}; mask = None
        for it in range(self.iters):
            last = it == self.iters - 1; P = self.step if (last or self.stepnm is None) else self.stepnm; nn = {tuple(v): k for k, v in P.ins.items()}
            c0 = time.perf_counter(); corr = lookup(pyr, x0 + flow).transpose(1, 2, 0)[None]; fl = np.stack([flow, np.zeros_like(flow)], -1)[None]; c1 = time.perf_counter()
            o = P({nn[(56, 84, 128)]: n0, nn[(28, 42, 128)]: n1, nn[(56, 84, 384)]: z0, nn[(28, 42, 384)]: z1, nn[(56, 84, 36)]: corr, nn[(56, 84, 2)]: fl}); c2 = time.perf_counter()
            n0 = by_shape(o, (56, 84, 128)); n1 = by_shape(o, (28, 42, 128)); df = by_shape(o, (56, 84, 1)); flow = np.clip(flow + df[0, :, :, 0], -11.0, 1.5)
            if last: mask = by_shape(o, (56, 84, 576))
            if self.dump is not None: self.dump[f"flow{it}"] = flow.copy()
            self._add("lookup", c1 - c0); self._add("step(hailo)", c2 - c1)
        return flow, mask
    def finish(self, flow, mask):
        """stage 3: convex upsampling to full size (CPU) -> positive disparity"""
        t3 = time.perf_counter(); d = -upsample_fast(flow, mask[0]); self._add("upsample", time.perf_counter() - t3); return d
    def disparity(self, left_rgb, right_rgb):
        """RGB uint8 (448,672,3) each -> positive disparity (448,672) float32 (one frame at a time)"""
        return self.finish(*self.iterate(self.encode(left_rgb, right_rgb)))
    def stream(self, pairs, workers=int(os.environ.get("WORKERS", 2))):
        """pairs: iterable of (left_rgb, right_rgb). Yields disparities in order. Stages run in their own threads (encode -> `workers` x iterate -> finish), so the CPU work of one frame
        overlaps the chip work of the others; two iterate workers keep the chip busy while one of them is in its CPU lookup."""
        import queue
        END = object(); err = []; feed, q1, q2, q3 = queue.Queue(2), queue.Queue(1), queue.Queue(1), queue.Queue(4)
        def guard(fn):
            def w():
                try: fn()
                except BaseException as e: err.append(e); q3.put(END)
            return w
        def src():
            for k, lr in enumerate(pairs): feed.put((k, lr))
            feed.put(END)
        def enc():
            while True:
                x = feed.get()
                if x is END: break
                q1.put((x[0], self.encode(*x[1])))
            for _ in range(workers): q1.put(END)
        done_it = [0]
        def it():
            while True:
                x = q1.get()
                if x is END: break
                q2.put((x[0], self.iterate(x[1])))
            with self.lock: done_it[0] += 1; last = done_it[0] == workers
            if last: q2.put(END)
        def fin():
            while True:
                x = q2.get()
                if x is END: break
                q3.put((x[0], self.finish(*x[1])))
            q3.put(END)
        ts = [threading.Thread(target=guard(f), daemon=True) for f in [src, enc, fin] + [it] * workers]
        for t in ts: t.start()
        got = {}; nxt = 0
        while True:
            x = q3.get()
            if x is END: break
            got[x[0]] = x[1]
            while nxt in got: yield got.pop(nxt); nxt += 1
        if err: raise err[0]
    def close(self): self.pipe.__exit__(None, None, None)


def by_shape(named, shape):
    hit = [k for k, v in named.items() if tuple(v.shape[1:]) == tuple(shape)]
    assert len(hit) == 1, (shape, [(k, v.shape) for k, v in named.items()]); return named[hit[0]]


class HailoRaft:
    """iters-1 iterations use the step without the mask head (if raft_stepnm.hef exists), the last one the full step."""
    def __init__(self, hef_dir, iters=7, vd=None):
        """vd = an existing VDevice to share (the vest's chip); None opens its own."""
        if vd is None: p = VDevice.create_params(); p.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN; vd = VDevice(p)
        self.vd = vd; self.iters = iters
        self.encl = Piece(self.vd, hef_dir + "/raft_encl.hef", FormatType.UINT8); self.encr = Piece(self.vd, hef_dir + "/raft_encr.hef", FormatType.UINT8)
        u8 = ("input_layer3", "input_layer4") if os.environ.get("U8Z", "1") == "1" else ()          # the two big context tensors never change during the iterations: quantise once per frame
        self.step = Piece(self.vd, hef_dir + "/raft_step.hef", FormatType.FLOAT32, u8); self.t = {}; self.dump = None   # dump = {} to record tensors for checking against float
        nm = hef_dir + "/raft_stepnm.hef"; self.stepnm = Piece(self.vd, nm, FormatType.FLOAT32, u8) if os.path.exists(nm) and os.environ.get("NOMASK", "1") == "1" else None
        self.lock = threading.Lock()
    def _add(self, k, dt):
        with self.lock: self.t[k] = self.t.get(k, 0) + dt
    def encode(self, left_rgb, right_rgb):
        """stage 1: two encoders on the chip + correlation pyramid on the CPU"""
        t0 = time.perf_counter(); a = self.encl({list(self.encl.ins)[0]: left_rgb[None]}); b = self.encr({list(self.encr.ins)[0]: right_rgb[None]}); t1 = time.perf_counter(); self._add("encoders", t1 - t0)
        n0 = by_shape(a, (56, 84, 128)); n1 = by_shape(a, (28, 42, 128)); z0 = by_shape(a, (56, 84, 384)); z1 = by_shape(a, (28, 42, 384)); f1 = by_shape(a, (56, 84, 256))[0]; f2 = list(b.values())[0][0]
        pyr = corr_pyramid(f1.transpose(2, 0, 1), f2.transpose(2, 0, 1))
        if self.dump is not None: self.dump.update(n0=n0[0], n1=n1[0], z0=z0[0], z1=z1[0], f1=f1, f2=f2)
        names = {tuple(v): k for k, v in self.step.ins.items()}; zq = names[(56, 84, 384)], names[(28, 42, 384)]
        if self.step.q: z0 = self.step.quant(zq[0], z0); z1 = self.step.quant(zq[1], z1)
        self._add("corr", time.perf_counter() - t1); return dict(n0=n0, n1=n1, z0=z0, z1=z1, pyr=pyr)
    def iterate(self, st):
        """stage 2: the GRU iterations (chip) with the correlation lookup (CPU) in between. -> (flow, mask)"""
        n0, n1, z0, z1, pyr = st["n0"], st["n1"], st["z0"], st["z1"], st["pyr"]; H, W = 56, 84; x0 = np.tile(np.arange(W, dtype=np.float32), (H, 1)); flow = np.zeros((H, W), np.float32)
        names = {tuple(v): k for k, v in self.step.ins.items()}; mask = None
        for it in range(self.iters):
            last = it == self.iters - 1; P = self.step if (last or self.stepnm is None) else self.stepnm; nn = {tuple(v): k for k, v in P.ins.items()}
            c0 = time.perf_counter(); corr = lookup(pyr, x0 + flow).transpose(1, 2, 0)[None]; fl = np.stack([flow, np.zeros_like(flow)], -1)[None]; c1 = time.perf_counter()
            o = P({nn[(56, 84, 128)]: n0, nn[(28, 42, 128)]: n1, nn[(56, 84, 384)]: z0, nn[(28, 42, 384)]: z1, nn[(56, 84, 36)]: corr, nn[(56, 84, 2)]: fl}); c2 = time.perf_counter()
            n0 = by_shape(o, (56, 84, 128)); n1 = by_shape(o, (28, 42, 128)); df = by_shape(o, (56, 84, 1)); flow = np.clip(flow + df[0, :, :, 0], -11.0, 1.5)
            if last: mask = by_shape(o, (56, 84, 576))
            if self.dump is not None: self.dump[f"flow{it}"] = flow.copy()
            self._add("lookup", c1 - c0); self._add("step(hailo)", c2 - c1)
        return flow, mask
    def finish(self, flow, mask):
        """stage 3: convex upsampling to full size (CPU) -> positive disparity"""
        t3 = time.perf_counter(); d = -upsample_fast(flow, mask[0]); self._add("upsample", time.perf_counter() - t3); return d
    def disparity(self, left_rgb, right_rgb):
        """RGB uint8 (448,672,3) each -> positive disparity (448,672) float32 (one frame at a time)"""
        return self.finish(*self.iterate(self.encode(left_rgb, right_rgb)))
    def stream(self, pairs):
        """pairs: iterable of (left_rgb, right_rgb). Yields disparities in order. The three stages run in their own threads, so the CPU work of one frame overlaps the chip work of the next."""
        import queue
        q1, q2, q3 = queue.Queue(1), queue.Queue(1), queue.Queue(2); END = object(); err = []
        def run(fn, qi, qo):
            try:
                while True:
                    x = qi.get()
                    if x is END: break
                    qo.put(fn(x))
            except BaseException as e: err.append(e)
            finally: qo.put(END)
        feed = queue.Queue(2)
        def src():
            for lr in pairs: feed.put(lr)
            feed.put(END)
        ts = [threading.Thread(target=src), threading.Thread(target=run, args=(lambda lr: self.encode(*lr), feed, q1)), threading.Thread(target=run, args=(lambda st: self.iterate(st), q1, q2)), threading.Thread(target=run, args=(lambda fm: self.finish(*fm), q2, q3))]
        for t in ts: t.daemon = True; t.start()
        while True:
            x = q3.get()
            if x is END: break
            yield x
        if err: raise err[0]
    def close(self):
        for p in (self.stepnm, self.step, self.encr, self.encl):
            if p is not None: p.close()


if __name__ == "__main__":
    hd, wd = sys.argv[1], sys.argv[2].rstrip("/"); ids = [int(x) for x in sys.argv[3:]]
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..")); from nav.depth import StereoDepth
    sd = StereoDepth(size=(656, 492), rows=(0.12, 1.0)); R = HailoRaft(hd, int(os.environ.get("ITERS", 7))); out = {}; R.dump = {} if os.environ.get("DUMP") else None
    try:
        def pair(i):
            l, r = sd.rectify(cv2.imread(f"{wd}/left/{i:06d}.jpg"), cv2.imread(f"{wd}/right/{i:06d}.jpg"))
            PT = (448 - (sd.y1 - sd.y0)) // 2      # same split as RAFT's InputPadder: top gets the smaller half
            pad = lambda im: cv2.copyMakeBorder(cv2.cvtColor(im[sd.y0:sd.y1], cv2.COLOR_BGR2RGB), PT, 448 - (sd.y1 - sd.y0) - PT, 8, 8, cv2.BORDER_REPLICATE)
            return pad(l), pad(r)
        yolo = None
        if os.environ.get("YOLO"):      # YOLO=<target fps>: run the vest's YOLOv8s on the same chip in another thread, to see what sharing costs both
            from nav.detector import Detector
            det = Detector(target=R.vd); img = cv2.imread(f"{wd}/left/{ids[0]:06d}.jpg"); stop = threading.Event(); cnt = [0, 0.0]; per = 1.0 / float(os.environ["YOLO"])
            def yl():
                while not stop.is_set():
                    t = time.perf_counter(); det.detect(img); cnt[0] += 1; cnt[1] += time.perf_counter() - t; time.sleep(max(0, per - (time.perf_counter() - t)))
            yolo = (threading.Thread(target=yl, daemon=True), stop, cnt)
        pairs = [pair(i) for i in ids]      # images are prepared first so that only the RAFT work is timed
        if os.environ.get("STREAM"):
            if yolo: yolo[0].start()
            gen = R.stream(pairs); out[ids[0]] = next(gen); R.t.clear(); t0 = time.perf_counter()      # first frame = warm-up
            # (the pipeline keeps working on the next frames while we wait; the timed part is the rest)
            for i in ids[1:]: out[i] = next(gen)
        else:
            if yolo: yolo[0].start()
            for k, i in enumerate(ids):
                if k == 1: R.t.clear(); t0 = time.perf_counter()
                out[i] = R.disparity(*pairs[k])
        n = max(1, len(ids) - 1); dt = time.perf_counter() - t0 if len(ids) > 1 else 1.0
        if yolo: yolo[1].set(); yolo[0].join(5)
        if yolo: print(f"YOLOv8s alongside: {yolo[2][0]} detections in {dt:.1f} s = {yolo[2][0]/dt:.1f} /s, {yolo[2][1]/max(1,yolo[2][0])*1000:.0f} ms each (asked for {os.environ['YOLO']} /s)")
        print(f"{n} frames after warm-up: {dt/n*1000:.0f} ms/frame = {n/dt:.2f} fps;  per frame ms:", {k: round(v / n * 1000) for k, v in R.t.items()})
        if os.environ.get("DUMP"): np.savez(os.path.join(hd, "pi_dump.npz"), **R.dump)
        np.savez(os.path.join(hd, "pi_disparity.npz"), ids=np.array(ids), disp=np.stack([out[i] for i in ids]))
    finally: R.close()
