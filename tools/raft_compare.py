"""Beep decisions of the CURRENT vest code fed with stereo (SGBM) depth or with another matcher's depth.   usage: raft_compare.py <method> <walk folder name>
method = sgbm | raft | banet_sf | banet_kitti | hitnet (the depth_cache_<method>.npz of the walk); add _seg (e.g. sgbm_seg) to take the cue from FastSAM segments (tools/seg_cues.py)
writes ev_raft/<method>_<walk>.json = [[frame, sounded, nearest beep distance m, blurred], ...]  (everything else - rectification, filter, floor, cues, arbiter, blur gate - is identical)"""
import os, sys, json, hashlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, ".."))
method, w = sys.argv[1:3]; SEG = method.endswith("_seg"); base = method[:-4] if SEG else method; W = os.path.join(H, "..", "captures", "walks") + "/"
import tools.build_review as B
from tools.replay import load, rerun
meta, recs, _ = load(W + w); tag = B.tag_for(w) if base == "sgbm" else base
ver = hashlib.md5(open(os.path.join(H, "..", "nav", "depth.py"), "rb").read()).hexdigest()[:8]
z = np.load(W + w + "/depth_cache_%s.npz" % tag)
if str(z["ver"]) != ver or len(z["depth"]) != len(recs): sys.exit("cache %s of %s does not match the code/frames: refusing to silently recompute" % (tag, w))
os.environ["CACHE_TAG"] = tag; os.environ["NEURAL_GATE"] = "0"
if SEG:
    import tools.seg_cues as SC; z = np.load(W + w + "/sam_labels.npz")["lab"]; assert len(z) == len(recs), "sam_labels does not match the frames"; SC.install(z)
out = rerun(W + w, recs, meta); os.makedirs(os.path.join(H, "..", "ev_raft"), exist_ok=True)
json.dump([[o["i"], bool(o["audio"]) and not o.get("blurred"), (o["audio"][0]["dist"] if o["audio"] else None), bool(o.get("blurred"))] for o in out], open(os.path.join(H, "..", "ev_raft", "%s_%s.json" % (method, w)), "w"))
if SEG: SC.save_stats(os.path.join(H, "..", "ev_raft", "%s_%s_segs.json.gz" % (method, w)))
print("ok", method, w, len(out))
