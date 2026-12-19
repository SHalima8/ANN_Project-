"""My models: 1D ResNet (M3) and mixed dilated 1D ResNet (M4)."""

from .resnet1d import ResBlock1D, ResNet1D, build_model, resnet1d_m3, resnet1d_m4

__all__ = ["ResBlock1D", "ResNet1D", "resnet1d_m3", "resnet1d_m4", "build_model"]
