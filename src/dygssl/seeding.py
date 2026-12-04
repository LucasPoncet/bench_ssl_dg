"""Global seeding of Python, NumPy and PyTorch random number generators."""

import random

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Seed the Python, NumPy and PyTorch (CPU and CUDA) global random number generators.

    Components must not rely on the global generators (invariant A.5.3): they receive an
    explicit `torch.Generator`. Global seeding only covers third-party code, such as weight
    initialisation in `torch.nn` layers.

    Args:
        seed: Seed shared by all generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
