import sys, tarfile, json, collections
for n in sys.argv[1:]:
    t = tarfile.open(n + "_in.har"); m = [x for x in t.getnames() if x.endswith(".hn") or x.endswith("native.hn")]
    L = json.load(t.extractfile(m[0]))["layers"]; c = collections.Counter(l["type"] for l in L.values()); print(n, len(L), dict(c))
