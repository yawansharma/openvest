import onnx, collections
from onnx import numpy_helper
m = onnx.load("depthpro2s_256x192.onnx"); g = m.graph
init = {t.name: list(t.dims) for t in g.initializer}
prod = {o: n for n in g.node for o in n.output}; cons = collections.defaultdict(list)
for n in g.node:
    for i in n.input: cons[i].append(n)
print("OPS", dict(collections.Counter(n.op_type for n in g.node)))
idx = {id(n): k for k, n in enumerate(g.node)}
lns = [n for n in g.node if n.op_type == "LayerNormalization"]
start = idx[id(lns[2])]; end = idx[id(lns[4])]
for k in range(start, end):
    n = g.node[k]
    print(k, n.op_type, n.name[-45:], "<-", [("W%s" % init[i]) if i in init else str(idx.get(id(prod.get(i)), "in")) for i in n.input])
