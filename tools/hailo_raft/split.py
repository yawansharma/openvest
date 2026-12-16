"""RAFT-Stereo (realtime) cut into pieces that suit the Hailo-8, plus the parts that stay on the CPU.
 ENCODER   (Hailo)  two images -> context states, precomputed GRU inputs, two feature maps      [convolutions, instance norm]
 STEP      (Hailo)  one refinement step: GRU states + correlation features + flow -> new states, flow change, upsampling mask  [convolutions, sigmoid, tanh, resize]
 CPU       correlation volume (matrix product), its lookup (1-D linear sampling, the part Hailo cannot do), softmax upsampling
Written so that the result can be compared with the unsplit network (check_split.py)."""
import os, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _trunk(c, x):
    x = c.relu1(c.norm1(c.conv1(x))); return c.layer3(c.layer2(c.layer1(x)))


class EncL(nn.Module):
    """left image: context states, precomputed GRU inputs and the left feature map (the compiler cannot batch the two images, so each image is its own pass)"""
    def __init__(self, net):
        super().__init__(); self.n = net
    def forward(self, im):                            # RGB 0..255 (1,3,H,W), H and W multiples of 32
        n = self.n; c = n.cnet; x = _trunk(c, 2 * (im / 255.0) - 1.0); f = n.conv2(x)
        o8 = [m(x) for m in c.outputs08]; o16 = [m(c.layer4(x)) for m in c.outputs16]
        net = [torch.tanh(o[0]) for o in (o8, o16)]; inp = [torch.relu(o[1]) for o in (o8, o16)]
        zqr = [conv(i) for i, conv in zip(inp, n.context_zqr_convs)]     # (1,384,.,.) each: z, r, q parts in that order
        return net[0], net[1], zqr[0], zqr[1], f


class EncR(nn.Module):
    """right image: only the feature map"""
    def __init__(self, net):
        super().__init__(); self.n = net
    def forward(self, im):
        n = self.n; return n.conv2(_trunk(n.cnet, 2 * (im / 255.0) - 1.0))


class Encoder(nn.Module):
    def __init__(self, net):
        super().__init__(); self.l = EncL(net); self.r = EncR(net)
    def forward(self, im1, im2):
        a = self.l(im1); return a[0], a[1], a[2], a[3], a[4], self.r(im2)


class Step(nn.Module):
    def __init__(self, net):
        super().__init__(); self.n = net
    def forward(self, net0, net1, zqr0, zqr1, corr, flow):    # flow: (1,2,h,w) with the second channel 0
        ub = self.n.update_block; i0 = list(zqr0.split(128, dim=1)); i1 = list(zqr1.split(128, dim=1)); net = [net0, net1]
        net = ub(net, [i0, i1], iter32=False, iter16=True, iter08=False, update=False)       # slow-fast: extra update of the 1/16 level
        net, mask, delta = ub(net, [i0, i1], corr, flow, iter32=False, iter16=True)
        return net[0], net[1], delta[:, :1], mask


class StepNoMask(Step):
    """Same as Step but without the 576-channel upsampling-mask head: used for every iteration except the last (saves chip time and transfer)."""
    def forward(self, net0, net1, zqr0, zqr1, corr, flow):
        ub = self.n.update_block; i0 = list(zqr0.split(128, dim=1)); i1 = list(zqr1.split(128, dim=1)); net = [net0, net1]
        net = ub(net, [i0, i1], iter32=False, iter16=True, iter08=False, update=False)
        net, mask, delta = ub(net, [i0, i1], corr, flow, iter32=False, iter16=True)
        return net[0], net[1], delta[:, :1]


from cpu_parts import corr_pyramid, lookup, upsample      # numpy parts (also used on the Pi)


FLOW_CLIP = (-11.0, 1.5)      # 1/8-res px. The vest only keeps disparities 1..77 px (flow -9.6..0); anything beyond is junk, and its huge values would stretch the int8 range.


def run_split(enc, step, im1, im2, iters=7, enc_fn=None, step_fn=None):
    """enc_fn / step_fn let the caller put the Hailo (or emulator) in place of the float torch pieces. Returns disparity (positive) at full size."""
    with torch.no_grad():
        n0, n1, z0, z1, f1, f2 = (enc_fn or (lambda a, b: [t.numpy() for t in enc(a, b)]))(im1, im2)
        pyr = corr_pyramid(f1[0], f2[0]); H, W = n0.shape[2:]; x0 = np.tile(np.arange(W, dtype=np.float32), (H, 1)); flow = np.zeros((H, W), np.float32)
        for _ in range(iters):
            corr = lookup(pyr, x0 + flow); fl = np.stack([flow, np.zeros_like(flow)])[None]
            n0, n1, df, mask = (step_fn or (lambda *a: [t.numpy() for t in step(*[torch.from_numpy(np.ascontiguousarray(v)) for v in a])]))(n0, n1, z0, z1, corr[None], fl)
            flow = np.clip(flow + df[0, 0], *FLOW_CLIP)
    return -upsample(flow, mask[0])
