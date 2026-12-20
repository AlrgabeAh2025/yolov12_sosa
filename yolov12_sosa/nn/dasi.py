"""DASI: Dynamic Adaptive Scale-aware Interactive fusion module.

Reference: Xia & Li, "YOLOv12-BDA: A Dynamic Multi-Scale Architecture for
Small Weed Detection in Sesame Fields", Sensors 2025.
https://doi.org/10.3390/s25226927

Key contribution: replaces fixed-weight feature fusion with dynamic,
content-aware weights computed from the input features themselves.
This is the single most impactful module in YOLOv12-BDA, achieving
+10.00% mAP@50:95 improvement when added alone to YOLOv12n.

Mechanism:
    Given high-res (H) and low-res (L) features at the same spatial size:
    1. Compute mid-level feature m_i from current features
    2. α = sigmoid(m_i) — dynamic fusion weights per spatial position
    3. m'_i = α ⊙ L + (1 - α) ⊙ H — content-adaptive weighted sum
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DASI(nn.Module):
    """Dynamic Adaptive Scale-aware Interactive fusion (2 inputs → 1 output).

    Contract: receives a list of two tensors [high_res, low_res] that have
    been pre-aligned to the same spatial dimensions.
    """

    def __init__(self, c_high: int, c_low: int, c_out: int):
        super().__init__()
        # Project both inputs to same channel count
        self.proj_h = nn.Conv2d(c_high, c_out, 1, bias=False)
        self.bn_h = nn.BatchNorm2d(c_out)
        self.proj_l = nn.Conv2d(c_low, c_out, 1, bias=False)
        self.bn_l = nn.BatchNorm2d(c_out)

        # Fusion weight predictor
        self.alpha_net = nn.Sequential(
            nn.Conv2d(c_out, c_out // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out // 4, c_out, 1, bias=False),
        )

    def forward(self, xs):
        if not isinstance(xs, list) or len(xs) != 2:
            raise TypeError("DASI expects a list of two tensors.")

        high, low = xs
        h = F.silu(self.bn_h(self.proj_h(high)))
        l = F.silu(self.bn_l(self.proj_l(low)))

        # Dynamic fusion weights
        m = h + l
        alpha = torch.sigmoid(self.alpha_net(m))

        # Content-adaptive fusion
        fused = alpha * l + (1 - alpha) * h
        return fused
