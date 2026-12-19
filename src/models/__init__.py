"""1D neural network architectures for CS320 ECG Arrhythmia Classification."""

from .inception1d import Inception1DCNN, InceptionBlock1D, compare_bottleneck_ops
from .resnet1d import ResBlock1D, ResNet1D, build_model, resnet1d_m3, resnet1d_m4
from .vgg1d import VGG1DCNN, compare_stacked_3x3_vs_large_kernel

__all__ = [
    "VGG1DCNN",
    "InceptionBlock1D",
    "Inception1DCNN",
    "compare_stacked_3x3_vs_large_kernel",
    "compare_bottleneck_ops",
    "ResBlock1D",
    "ResNet1D",
    "resnet1d_m3",
    "resnet1d_m4",
    "build_model",
]
