"""Run 3-D convolutions with 2-D operations (the Hailo compiler only does 2-D).
A volume (C, D, H, W) is stored as a 2-D picture (D*C, H, W): channel index = d*C + c.
 - a (kd,kh,kw) convolution = sum over the kd depth taps of a 2-D convolution (kh,kw) done separately inside every depth slice (a grouped convolution, groups = D),
   the taps read neighbouring slices (slices of the channel axis, zero padded at the ends);
 - a (kd,1,1) convolution with large kd is done as one 1x1 convolution with a banded weight matrix.
Weights come straight from the 3-D layer, so the result is the same numbers (checked in the test at the bottom)."""
import torch, torch.nn as nn, torch.nn.functional as F

class Conv3dFold(nn.Module):
    def __init__(s, conv, D, banded=False):
        super().__init__(); kd, kh, kw = conv.kernel_size; sd, sh, sw = conv.stride; pd, ph, pw = conv.padding
        assert conv.groups == 1 and conv.dilation == (1, 1, 1) and sd == 1, "stride in depth not handled here"
        s.D, s.kd, s.pd, s.Ci, s.Co = D, kd, pd, conv.in_channels, conv.out_channels; s.banded = banded
        W = conv.weight.data                                            # (Co, Ci, kd, kh, kw)
        if banded:                                                      # one dense 1x1 conv: (D*Ci) -> (D*Co); only for kh=kw=1
            assert kh == 1 and kw == 1
            M = torch.zeros(D * s.Co, D * s.Ci)
            for d in range(D):
                for t in range(kd):
                    e = d + t - pd
                    if 0 <= e < D: M[d * s.Co:(d + 1) * s.Co, e * s.Ci:(e + 1) * s.Ci] = W[:, :, t, 0, 0]
            s.c = nn.Conv2d(D * s.Ci, D * s.Co, 1, bias=False); s.c.weight.data = M[:, :, None, None].clone()
        else:
            s.taps = nn.ModuleList()
            for t in range(kd):
                c = nn.Conv2d(D * s.Ci, D * s.Co, (kh, kw), stride=(sh, sw), padding=(ph, pw), groups=D, bias=False)
                c.weight.data = W[:, :, t].repeat(D, 1, 1, 1).clone(); s.taps.append(c)            # same weights in every depth slice
        s.bias = nn.Parameter(conv.bias.data.repeat(D).view(1, -1, 1, 1).clone()) if conv.bias is not None else None
    def forward(s, x):
        if s.banded: y = s.c(x)
        else:
            C = s.Ci; xp = F.pad(x, (0, 0, 0, 0, s.pd * C, s.pd * C)) if s.pd else x            # zero slices at both ends of the depth axis
            y = None
            for t, c in enumerate(s.taps):
                z = c(xp[:, t * C:(t + s.D) * C]); y = z if y is None else y + z
        return y + s.bias if s.bias is not None else y

if __name__ == "__main__":
    torch.manual_seed(0); D, H, W = 24, 16, 20
    for ks, pad, banded in (((3, 3, 3), (1, 1, 1), False), ((1, 3, 3), (0, 1, 1), False), ((17, 1, 1), (8, 0, 0), True), ((3, 3, 3), (1, 1, 1), False)):
        c3 = nn.Conv3d(28, 28, ks, padding=pad); x = torch.randn(1, 28, D, H, W)
        ref = c3(x); f = Conv3dFold(c3, D, banded)
        xf = x.permute(0, 2, 1, 3, 4).reshape(1, D * 28, H, W); y = f(xf).reshape(1, D, 28, H, W).permute(0, 2, 1, 3, 4)
        print(ks, "banded" if banded else "grouped", "max |fold - conv3d| =", float((ref - y).abs().max()))
