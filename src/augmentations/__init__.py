# Author: Haoqin Zhang
# Module: augmentations package

from .signal_transforms import gaussian_noise_injection, time_shift_amplitude_scale
from .mixup import mixup_signals
from .smote import smote_oversample
from .conditional_gan import ConditionalGAN1D

__all__ = [
    "gaussian_noise_injection",
    "time_shift_amplitude_scale",
    "mixup_signals",
    "smote_oversample",
    "ConditionalGAN1D",
]
