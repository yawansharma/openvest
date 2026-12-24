import sys, tarfile, json, collections
for n in sys.argv[1:]:
    t = tarfile.open(n); m = [x for x in t.getnames() if x.endswith(".hn") or x.endswith("native.hn")]
    h = json.load(t.extractfile(m[0])); print(n, len(h["layers"]), dict(collections.Counter(v["type"] for v in h["layers"].values())))
