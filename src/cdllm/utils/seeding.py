"""Reproducible seeding across numpy, Python ``random``, numba, and torch.

The five-seed protocol used in the experiments (seeds 42, 123, 456, 789, 1337)
relies on every stochastic component being pinned from a single integer. The
numba kernels in :mod:`cdllm.tm` seed their own internal RNG separately (the
seed is threaded through the ``fit`` call), so this helper covers the host-side
sources only.

Mirrors ``clauseguard-llm-graphtm/src/clauseguard/utils/seeding.py``; the torch
branch is kept for the embedding featuriser even though the Tsetlin Machine
itself is gradient-free.
"""

from __future__ import annotations

import os
import random


def seed_all(seed: int) -> None:
    """Seed every host-side RNG we touch, tolerant of missing optional deps."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass


#: The canonical seed set for every multi-seed experiment in the paper.
SEEDS: tuple[int, ...] = (42, 123, 456, 789, 1337)
