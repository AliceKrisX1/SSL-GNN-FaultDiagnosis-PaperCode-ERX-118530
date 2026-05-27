# Author: Haoqin Zhang
# Module: losses package

from .supervised import supervised_cross_entropy
from .consistency import consistency_loss
from .sparsity import sparsity_penalty
from .laplacian_smoothing import laplacian_penalty
from .diffusion_loss import diffusion_mse_loss

__all__ = [
    "supervised_cross_entropy",
    "consistency_loss",
    "sparsity_penalty",
    "laplacian_penalty",
    "diffusion_mse_loss",
]
