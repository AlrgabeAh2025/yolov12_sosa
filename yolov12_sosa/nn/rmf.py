"""RMF: Reparameterized Multi-scale Fusion module.

Reference: "Adaptive multi-scale attention networks fusion in YOLOv12-LSE",
Applied Optics 2025.

Parallel 3×3, 5×5, 7×7 convs with learnable fusion weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMF(nn.Module):
    """Reparameterized Multi-scale Fusion.

    Input:  (B, C_in, H, W)
    Output: (B, C_out, H, W)
    """

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        mid = max(c_out // 2, 8)

        # Branch 1: 3×3
        self.branch_3 = nn.Sequential(
            nn.Conv2d(c_in, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )
        # Branch 2: 5×5
        self.branch_5 = nn.Sequential(
            nn.Conv2d(c_in, mid, 5, padding=2, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )
        # Branch 3: 7×7
        self.branch_7 = nn.Sequential(
            nn.Conv2d(c_in, mid, 7, padding=3, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

        self.w = nn.Parameter(torch.ones(3))
        self.eps = 1e-4

        self.refine = nn.Sequential(
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f3 = self.branch_3(x)
        f5 = self.branch_5(x)
        f7 = self.branch_7(x)

        wg = torch.relu(self.w)
        wg = wg / (wg.sum() + self.eps)

        fused = wg[0] * f3 + wg[1] * f5 + wg[2] * f7
        return self.refine(fused)
