"""FastSAM-s ("segment everything") on the rectified LEFT image of every frame, offline on the 20-core machine.
usage: sam_labels.py <jobs.txt: 'walk_dir first last' per line> <workers>      -> <walk>/samparts/<first>.npz (label image per frame), then sam_merge.py joins them.
Label image: uint8 (492, 656), 0 = no segment, 1..N = segment ids (bigger segments painted first, smaller ones on top). Same 640-pixel input size, 0.4 confidence and
0.9 overlap limit as the defaults of the model that Hailo ships as fast_sam_s (the Hailo version is quantised, so numbers here may be a little optimistic)."""
import os, sys, json, time, numpy as np, cv2, torch, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from nav.depth import StereoDepth
W = os.environ.get("SAM_W", os.path.expanduser("~/openvest_offline/matchers/dl/sam/FastSAM-s.pt")); _m = [None]


def model():
    if _m[0] is None:
        from ultralytics import FastSAM
        _m[0] = FastSAM(W)
    return _m[0]


def labels_of(img_bgr, conf=0.4, iou=0.9):
    r = model()(img_bgr, imgsz=640, conf=conf, iou=iou, retina_masks=True, verbose=False, device="cpu")[0]
    h, w = img_bgr.shape[:2]; lab = np.zeros((h, w), np.uint8)
    if r.masks is None: return lab
    m = r.masks.data.cpu().numpy() > 0.5
    if m.shape[1:] != (h, w): m = np.stack([cv2.resize(x.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0 for x in m])
    order = np.argsort(-m.reshape(len(m), -1).sum(1))[:254]
    for k, j in enumerate(order, 1): lab[m[j]] = k
    return lab


def work(j):
    torch.set_num_threads(1); cv2.setNumThreads(1)
    d, a0, a1 = j.split(); a0, a1 = int(a0), int(a1); od = d + "/samparts"; f = od + "/%06d.npz" % a0
    if os.path.exists(f): return
    meta = json.load(open(d + "/meta.json")); SIZE = tuple(meta.get("size", (656, 492))); sd = StereoDepth(size=SIZE, rows=(0.12, 1.0))
    ids = [json.loads(l)["i"] for l in open(d + "/decisions.jsonl") if "mark" not in l][a0:a1]; out = []; t0 = time.time()
    for i in ids:
        lf = cv2.imread(f"{d}/left/{i:06d}.jpg"); rf = cv2.imread(f"{d}/right/{i:06d}.jpg"); l, _ = sd.rectify(lf, rf); out.append(labels_of(l))
    os.makedirs(od, exist_ok=True); np.savez_compressed(od + "/%06d.tmp.npz" % a0, lab=np.stack(out)); os.replace(od + "/%06d.tmp.npz" % a0, f)
    print("done", os.path.basename(d), a0, a1, "%.2f s/frame" % ((time.time() - t0) / max(1, len(ids))), flush=True)


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "one":     # one chunk in its own process:  sam_labels.py one <walk_dir> <first> <last>   (the forked pool below hung on this machine)
    work(" ".join(sys.argv[2:5])); sys.exit(0)
if __name__ == "__main__":
    jobs = [l.strip() for l in open(sys.argv[1]) if l.strip()]; model()
    with mp.get_context("fork").Pool(int(sys.argv[2])) as p: list(p.imap_unordered(work, jobs, chunksize=1))
    print("SAMDONE", flush=True)
