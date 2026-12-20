"""BiFPN-style weighted fusion (two inputs, one output)."""

import torch
import torch.nn as nn

from ultralytics.nn.modules import Conv


class BiFPNWFF2(nn.Module):
    """Fuse two aligned feature maps with fast normalized weights and 1×1 projection.

    Contract: same as `Concat` in Ultralytics — `forward` receives a list of tensors.
    """

    def __init__(self, c_a: int, c_b: int, c_out: int):
        super().__init__()
        self.proj_a = Conv(c_a, c_out, 1, act=True)
        self.proj_b = Conv(c_b, c_out, 1, act=True)
        self.w = nn.Parameter(torch.ones(2))
        self.eps = 1e-4
        self.fuse = Conv(c_out, c_out, 1, act=True)

    def forward(self, xs):
        if not isinstance(xs, list):
            raise TypeError("BiFPNWFF2 expects a list of two tensors (multi-index `f`).")
        a, b = xs
        a, b = self.proj_a(a), self.proj_b(b)
        wg = torch.relu(self.w)
        wg = wg / (wg.sum() + self.eps)
        y = wg[0] * a + wg[1] * b + self.eps
        return self.fuse(y)
