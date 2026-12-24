#!/usr/bin/env python3
"""Depth Pro 2 Small -> a fixed-size, single-picture ONNX that the Hailo Dataflow Compiler has a chance of taking.

For one picture Depth Pro 2 S is a plain ViT-S/16 (DINOv3) plus a DPT decoder. Changes made here; apart from the divisor TEMPER (below) none of them changes the maths:
  * one frame only (the cross-frame blocks then attend within that frame; as in the original they leave the 5 class/register tokens unchanged, done with a 0/1 mask)
  * fixed input size, so the rotary position embedding becomes two constant tables and one constant 64x64 matrix
    (no slicing off the 5 class/register tokens: their rows in the tables are cos=1, sin=0)
  * LayerScale multiplied into the weights before it
  * the separate focal-length model is left out: our cameras are calibrated
Output is inverse depth; metres = f_px / (width * inverse_depth), with f_px in pixels of the model input.
For the full picture that is  (537 / 656) / inverse_depth  at any input size.
Weights are research / non-commercial only (Apple ML Research Model licence): never commit them or the ONNX/HEF files.
usage: dp2env/bin/python -I export_dp2s.py [WxH ...]      (multiples of 32; default 256x192 384x288)"""
import os, sys, copy, numpy as np, torch
from torch import nn

torch.set_num_threads(int(os.environ.get("THREADS", "2")))
# The one change that is NOT exact.  In the first block the numbers going into the softmax reach about 2 million (tens elsewhere), so the softmax there is
# as good as "take the largest", and no fixed-point format on the chip can hold them.  Dividing them by 4000 changed the depth by 0.1 % (median; worst picture 0.5 %).
TEMPER = {0: float(os.environ.get("TEMPER0", "4000"))}
# SPLIT=1 keeps the 5 class/register tokens in a stream of their own. Two of them carry values up to about 1200 in two channels, where the picture
# tokens stay far smaller; in one tensor they would set the 8-bit step for everything.  Exact: only the grouping of the numbers changes.
SPLIT = os.environ.get("SPLIT") == "1"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
MDIR = ROOT + "/models/depthpro2"
sys.path.insert(0, MDIR + "/ml-depth-pro-2/src/depth_pro_2")
from network.encoder import MultiViewEncoder                 # Apple's code, used as the reference
from network.decoder import DPTDecoder, create_inverse_depth_head
from timm.layers.pos_embed_sincos import apply_rot_embed_cat


class Reference(nn.Module):
    """Depth Pro 2 S as released, single frame, without the focal-length model."""

    def __init__(self):
        super().__init__()
        self.encoder = MultiViewEncoder("vit_small_patch16_dinov3", (2, 5, 8, 11), (5, 7, 9, 11), (48, 96, 192, 384))
        self.decoder = DPTDecoder((48, 96, 192, 384), 64)
        self.head = create_inverse_depth_head(self.decoder.dim_out)

    def forward(self, x):
        features, grid = self.encoder.encode(x)
        return self.head(self.decoder(self.encoder.reassemble_tokens(features, grid)))


def load_reference():
    m = Reference(); sd = torch.load(MDIR + "/depthpro2-s-bgcc6f8bg3.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(sd, strict=True); return m.eval()


class Flat(nn.Module):
    """One transformer block written out in the plain form the Hailo parser takes: separate q/k/v layers (no picking them out of one tensor),
    rotary step on (1, tokens, channels) with full-size constant tables, then the usual split into heads."""

    def __init__(self, blk, cos, sin, perm, n, keep, temper=1.0):
        super().__init__()
        a = blk.attn
        assert a.qkv is not None and getattr(a, "gate", None) is None and isinstance(a.q_norm, nn.Identity), "unexpected attention layout"
        assert isinstance(getattr(a, "norm", nn.Identity()), nn.Identity), "attention has its own norm"
        self.n1, self.n2, self.proj, self.mlp = blk.norm1, blk.norm2, a.proj, blk.mlp
        c = a.qkv.in_features; h = a.num_heads; d = c // h; self.heads, self.d, self.n, self.c = h, d, n, c
        w = a.qkv.weight.detach(); bias = a.qkv.bias
        if a.q_bias is not None: bias = torch.cat((a.q_bias, a.k_bias, a.v_bias))
        bias = None if bias is None else bias.detach()
        self.q, self.k, self.v = (nn.Linear(c, c, bias=bias is not None) for _ in range(3))
        with torch.no_grad():
            for i, lin in enumerate((self.q, self.k, self.v)):
                f = d ** -0.5 / temper if i == 0 else 1.0       # the attention scale (and the block's divisor) go into the query weights
                lin.weight.copy_(w[i * c:(i + 1) * c] * f)
                if bias is not None: lin.bias.copy_(bias[i * c:(i + 1) * c] * f)
            for gamma, lin in ((blk.gamma_1, self.proj), (blk.gamma_2, self.mlp.fc2)):   # LayerScale -> into the weights
                if gamma is None: continue
                lin.weight.mul_(gamma[:, None])
                if lin.bias is not None: lin.bias.mul_(gamma)
            self.turn = nn.Linear(c, c, bias=False); self.turn.weight.copy_(torch.block_diag(*[perm.t()] * h))   # the rotation's signed swap, head by head
        self.register_buffer("cos", cos.repeat(1, h)[None]); self.register_buffer("sin", sin.repeat(1, h)[None])     # (1, tokens, channels)
        self.register_buffer("keep", None if keep is None else keep.expand(1, n, c).clone())

    def rope(self, t):
        return t * self.cos + self.turn(t) * self.sin

    def forward_split(self, p, t, npt):
        """The same block on (class/register tokens, picture tokens).  Only LayerNorm outputs, which are bounded, are joined for attention."""
        y = torch.cat([self.n1(p), self.n1(t)], dim=1); shape = (1, self.n, self.heads, self.d)
        q = self.rope(self.q(y)).reshape(shape).permute(0, 2, 1, 3); k = self.rope(self.k(y)).reshape(shape).permute(0, 2, 1, 3)
        v = self.v(y).reshape(shape).permute(0, 2, 1, 3)
        att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)), dim=-1)
        o = torch.matmul(att, v).permute(0, 2, 1, 3).reshape(1, self.n, self.c)
        t = t + self.proj(o[:, npt:]); t = t + self.mlp(self.n2(t))
        if self.keep is None:                    # cross-frame blocks leave the class/register tokens alone
            p = p + self.proj(o[:, :npt]); p = p + self.mlp(self.n2(p))
        return p, t

    def forward(self, x):
        y = self.n1(x); shape = (1, self.n, self.heads, self.d)
        q = self.rope(self.q(y)).reshape(shape).permute(0, 2, 1, 3); k = self.rope(self.k(y)).reshape(shape).permute(0, 2, 1, 3)
        v = self.v(y).reshape(shape).permute(0, 2, 1, 3)
        att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)), dim=-1)
        d = self.proj(torch.matmul(att, v).permute(0, 2, 1, 3).reshape(1, self.n, self.c))
        x = x + (d if self.keep is None else d * self.keep)
        d = self.mlp(self.n2(x))
        return x + (d if self.keep is None else d * self.keep)


class HailoDP2S(nn.Module):
    def __init__(self, ref, width, height):
        super().__init__()
        ref = copy.deepcopy(ref); enc = ref.encoder
        self.gh, self.gw = height // enc.patch_size, width // enc.patch_size; npt = enc.num_prefix_tokens; n = npt + self.gh * self.gw
        emb = enc.rope.get_embed(shape=(self.gh, self.gw)).detach().float()
        attn = enc.blocks[0].attn; d = attn.qkv.in_features // attn.num_heads; half = getattr(attn, "rotate_half", False)
        emb = emb.reshape(-1, emb.shape[-1]); assert emb.shape == (self.gh * self.gw, 2 * d), f"unexpected rope table {tuple(emb.shape)}"
        eye = torch.eye(d).expand(1, 1, d, d); zero = torch.zeros(d, d); one = torch.ones(d, d)   # probe the two halves of the table: one is cos, the other the rotation
        g = [apply_rot_embed_cat(eye, torch.cat(p, -1), half=half)[0, 0] for p in ((one, zero), (zero, one))]
        ci = 0 if torch.equal(g[0], torch.eye(d)) else 1; assert torch.equal(g[ci], torch.eye(d))
        perm = g[1 - ci]; tab = emb.split(d, -1)
        cos = torch.cat([torch.ones(npt, d), tab[ci]]); sin = torch.cat([torch.zeros(npt, d), tab[1 - ci]])
        self.patch = enc.patch_embed.proj; self.cls = enc.cls_token; self.reg = enc.reg_token; self.npt = npt
        keep = torch.ones(1, n, 1); keep[:, :npt] = 0       # in the cross-frame blocks Apple leaves the class/register tokens as they were, even for one frame
        self.blocks = nn.ModuleList(Flat(b, cos, sin, perm, n, keep if i in enc.cross_frame_blocks else None, TEMPER.get(i, 1.0)) for i, b in enumerate(enc.blocks))
        self.taps = enc.reassembled_blocks; self.reassemble = enc.reassemble; self.decoder = ref.decoder; self.head = ref.head
        assert isinstance(enc.patch_embed.norm, nn.Identity)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        feats = []
        if SPLIT:
            p = torch.cat([self.cls, self.reg], dim=1)
            for i, blk in enumerate(self.blocks):
                p, t = blk.forward_split(p, t, self.npt)
                if i in self.taps: feats.append(t)
        else:
            t = torch.cat([self.cls, self.reg, t], dim=1)
            for i, blk in enumerate(self.blocks):
                t = blk(t)
                if i in self.taps: feats.append(t[:, self.npt:])
        pyr = [layer(f.transpose(1, 2).reshape(1, -1, self.gh, self.gw)) for layer, f in zip(self.reassemble, feats)]
        return self.head(self.decoder(pyr))


if __name__ == "__main__":
    import onnx
    try: import onnxruntime
    except ImportError: onnxruntime = None                      # then only the PyTorch comparison is made here
    ref = load_reference()
    sizes = [tuple(int(v) for v in s.split("x")) for s in (sys.argv[1:] or ["256x192", "384x288"])]
    for w, h in sizes:
        assert w % 32 == 0 and h % 32 == 0
        flat = HailoDP2S(ref, w, h).eval(); torch.manual_seed(0); x = torch.randn(1, 3, h, w)
        out = f"{MDIR}/depthpro2s_{w}x{h}{'_split' if SPLIT else ''}.onnx"
        with torch.no_grad():
            a = ref(x); b = flat(x)
            torch.onnx.export(flat, x, out, opset_version=17, dynamo=False, input_names=["image"], output_names=["inv_depth"])
        c = onnxruntime.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0] if onnxruntime else b.numpy()
        m = onnx.load(out); onnx.checker.check_model(m)
        rel = lambda u, v: float(np.abs(u - v).max() / (np.abs(v).max() + 1e-9))
        print(f"{w}x{h}: rewrite vs original {rel(b.numpy(), a.numpy()):.2e}, ONNX vs original {rel(c, a.numpy()):.2e}  (largest difference / largest value)")
        print("   operators:", " ".join(f"{k}x{v}" for k, v in sorted(__import__("collections").Counter(n.op_type for n in m.graph.node).items())))
