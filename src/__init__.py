"""
YOLOv12-SOSA Source Package

Neural network modules and utilities for YOLOv12-SOSA architecture.
"""

__version__ = "1.0.0"
__author__ = "Research Team"

from .nn.register import register_custom_modules
from .nn.eca import ECA
from .nn.bifpn import BiFPNWFF2

__all__ = [
    "register_custom_modules",
    "ECA",
    "BiFPNWFF2",
]
