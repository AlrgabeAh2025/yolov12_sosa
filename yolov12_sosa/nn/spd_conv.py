"""SPD-Conv: Space-to-Depth + Convolution (stride-preserving downsampling).

Reference: Saha et al., "SPD-Conv: Building Deep Convolutional Neural Networks
for Small Object Detection", 2022.

Instead of discarding spatial information via strided convolution, SPD-Conv
reshapes spatial pixels into the channel dimension (space-to-depth) and then
applies a 1×1 convolution. This preserves fine-grained details critical for
detecting tiny objects like the red palm weevil.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules import Conv


class SPDConv(nn.Module):
    """Downsample 2× without losing spatial information, then project channels.

    Input  : (B, C_in, H, W)
    Output : (B, C_out, H/2, W/2)
    """

    def __init__(self, c_in: int, c_out: int, kernel_size: int = 1):
        super().__init__()
        # After space-to-depth, channels become 4 × c_in
        self.conv = Conv(c_in * 4, c_out, kernel_size, act=True)

    @staticmethod
    def _space_to_depth(x: torch.Tensor) -> torch.Tensor:
        """Reshape (B, C, H, W) → (B, 4C, H/2, W/2)."""
        B, C, H, W = x.shape
        # Handle odd spatial dims by padding
        if H % 2 != 0 or W % 2 != 0:
            x = F.pad(x, (0, W % 2, 0, H % 2))
            B, C, H, W = x.shape
        x = x.reshape(B, C, H // 2, 2, W // 2, 2)  # (B,C,H/2,2,W/2,2)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()  # (B,C,2,2,H/2,W/2)
        x = x.reshape(B, C * 4, H // 2, W // 2)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._space_to_depth(x)
        return self.conv(x)
