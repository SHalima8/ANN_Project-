"""1D CNN architectures aligned with CS320 Week 13 lectures."""

from .inception1d import Inception1DCNN, InceptionBlock1D, compare_bottleneck_ops
from .vgg1d import VGG1DCNN, compare_stacked_3x3_vs_large_kernel

__all__ = [
    "VGG1DCNN",
    "InceptionBlock1D",
    "Inception1DCNN",
    "compare_stacked_3x3_vs_large_kernel",
    "compare_bottleneck_ops",
]
