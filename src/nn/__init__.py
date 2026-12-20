"""
Neural Network Modules for YOLOv12-SOSA

Contains:
- ECA: Efficient Channel Attention
- BiFPNWFF2: Bidirectional Feature Pyramid Network with Weighted Fusion
- register_custom_modules: Registration utility for Ultralytics
"""

from .eca import ECA
from .bifpn import BiFPNWFF2
from .register import register_custom_modules

__all__ = ["ECA", "BiFPNWFF2", "register_custom_modules"]
