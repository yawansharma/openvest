"""Run chunks with a fork pool.  usage: matcher_pool.py <method> <jobs.txt: 'walk_dir first last' per line> <workers>   (skips chunks already done)"""
import os, sys, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matcher_lib, torch
METHOD = sys.argv[1]
def work(j):
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
    w, a, b = j.split()
    if os.path.exists("%s/%sparts/%06d.npz" % (w, METHOD, int(a))): return
    matcher_lib.run(METHOD, w, int(a), int(b))
if __name__ == "__main__":
    jobs = [l.strip() for l in open(sys.argv[2]) if l.strip()]
    matcher_lib._load(METHOD)                                                  # load once, before forking (the workers share the weights)
    with mp.get_context("fork").Pool(int(sys.argv[3])) as p: list(p.imap_unordered(work, jobs, chunksize=1))
    print("POOLDONE", METHOD, flush=True)
