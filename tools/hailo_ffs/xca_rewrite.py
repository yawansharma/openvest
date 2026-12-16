"""Re-express EdgeNeXt's SplitTransposeBlock (the attention blocks) with 1x1 convolutions and channel-first tensors so the Hailo compiler can read it.
Same numbers as the original (checked in float).  usage in the FFS venv:  xca_rewrite.py <ckpt_dir> <out_dir> <stage 1|2|3>  -> exports that block alone for a parse test."""
import os, sys, torch, torch.nn as nn, torch.nn.functional as F
os.environ["TORCH_COMPILE_DISABLE"] = "1"
REPO = os.path.expanduser("~/openvest_offline/newmodels/fastfoundationstereo/repo"); sys.path.insert(0, REPO)

class LN_C(nn.Module):
    """LayerNorm over the channel axis of an NCHW tensor, written out with plain ops (mean, subtract, square, mean, rsqrt-free divide)."""
    def __init__(s, ln): super().__init__(); s.w = nn.Parameter(ln.weight.data.view(1, -1, 1, 1).clone()); s.b = nn.Parameter(ln.bias.data.view(1, -1, 1, 1).clone()); s.eps = ln.eps
    def forward(s, x):
        mu = x.mean(1, keepdim=True); d = x - mu; v = (d * d).mean(1, keepdim=True)
        return d / torch.sqrt(v + s.eps) * s.w + s.b

def lin2conv(l): c = nn.Conv2d(l.in_features, l.out_features, 1); c.weight.data = l.weight.data[:, :, None, None].clone(); c.bias.data = l.bias.data.clone(); return c

class XBlock(nn.Module):
    def __init__(s, blk, H, W):
        super().__init__(); s.convs = blk.convs; s.heads = blk.xca.num_heads; s.H, s.W = H, W
        with torch.no_grad(): pos = blk.pos_embd((1, H, W)).reshape(1, -1, H * W).reshape(1, -1, H, W) if blk.pos_embd is not None else torch.zeros(1, blk.norm.normalized_shape[0], H, W)   # depends only on the picture size -> a constant
        s.register_buffer("pos", pos.clone()); s.norm_xca = LN_C(blk.norm_xca); s.norm = LN_C(blk.norm)
        s.qkv = lin2conv(blk.xca.qkv); s.proj = lin2conv(blk.xca.proj); s.fc1 = lin2conv(blk.mlp.fc1); s.fc2 = lin2conv(blk.mlp.fc2)
        s.temp = nn.Parameter(blk.xca.temperature.data.reshape(-1, 1, 1).clone()); s.gx = nn.Parameter(blk.gamma_xca.data.view(1, -1, 1, 1).clone()); s.g = nn.Parameter(blk.gamma.data.view(1, -1, 1, 1).clone())
    def attn_core(s, qkv, H, W):
        """qkv: (1, 3C, H, W) -> (1, C, H, W).  One head at a time with 3-D matmuls (the form the Hailo compiler reads).  Same as timm: L2-normalise over the picture, c x c attention, softmax, apply to v."""
        C = s.qkv.out_channels // 3; c = C // s.heads; N = H * W; outs = []
        for h in range(s.heads):
            q = qkv[:, h * c:(h + 1) * c].reshape(1, c, N); k = qkv[:, C + h * c:C + (h + 1) * c].reshape(1, c, N); v = qkv[:, 2 * C + h * c:2 * C + (h + 1) * c].reshape(1, c, N)
            q = q / (q.pow(2).sum(-1, keepdim=True).sqrt() + 1e-12); k = k / (k.pow(2).sum(-1, keepdim=True).sqrt() + 1e-12)
            a = torch.matmul(q, k.transpose(1, 2)) * s.temp[h]; a = a.softmax(-1); outs.append(torch.matmul(a, v).reshape(1, c, H, W))
        return torch.cat(outs, 1)
    def forward(s, x):
        sc = x; spx = x.chunk(len(s.convs) + 1, 1); sp = spx[0]; spo = []
        for i, c in enumerate(s.convs):
            if i > 0: sp = sp + spx[i]
            sp = c(sp); spo.append(sp)
        spo.append(spx[-1]); x = torch.cat(spo, 1); H, W = s.H, s.W   # fixed numbers, not read from the tensor, so the exported graph has no shape arithmetic
        x = x + s.pos
        o = s.attn_core(s.qkv(s.norm_xca(x)), H, W)
        x = x + s.gx * s.proj(o)
        y = s.fc2(F.gelu(s.fc1(s.norm(x)))) * s.g
        return sc + y

if __name__ == "__main__":
    ck, out, st = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(out, exist_ok=True); torch.autograd.set_grad_enabled(False)
    m = torch.load(f"{ck}/model_best_bp2_serialize.pth", map_location="cpu", weights_only=False); m.eval()
    blk = m.feature.stages[st].blocks[-1]; C = blk.norm.normalized_shape[0]; H, W = 448 // (4 * 2 ** (st - 0 if st else 0)) if False else 448 // (2 ** (st + 2)), 672 // (2 ** (st + 2))
    x = torch.randn(1, C, H, W); ref = blk(x); nb = XBlock(blk, H, W).eval(); got = nb(x)
    print(f"stage {st}: C={C} heads={nb.heads} map {H}x{W}  max |new - timm| = {float((ref - got).abs().max()):.2e} (values ~{float(ref.abs().mean()):.2f})")
    torch.onnx.export(nb, (x,), f"{out}/xblock{st}.onnx", opset_version=13, dynamo=False, input_names=["x"], output_names=["y"])
