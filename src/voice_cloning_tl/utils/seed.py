"""Deterministic seeding helpers across Python, NumPy, and optional PyTorch."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np

from voice_cloning_tl.utils._torch import resolve_torch

MAX_SEED = 2**32 - 1

__all__ = ["MAX_SEED", "seed_everything"]


def _validate_seed(seed: int) -> None:
    """Validate that seed is a non-boolean integer in [0, MAX_SEED]."""
    if not (isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed <= MAX_SEED):
        raise ValueError(f"seed must be an integer in [0, {MAX_SEED}], got {seed!r}.")


def _seed_torch(torch_module: Any, seed: int, *, deterministic_torch: bool) -> None:
    """Seed PyTorch CPU/CUDA generators and optionally enable deterministic cuDNN."""
    torch_module.manual_seed(seed)
    cuda = getattr(torch_module, "cuda", None)
    if cuda is not None and cuda.is_available():
        cuda.manual_seed_all(seed)

    if not deterministic_torch:
        return

    backends = getattr(torch_module, "backends", None)
    cudnn = getattr(backends, "cudnn", None) if backends is not None else None
    if cudnn is not None:
        cudnn.deterministic = True
        cudnn.benchmark = False


def seed_everything(
    seed: int,
    *,
    deterministic_torch: bool = False,
    torch_module: Any | None = None,
) -> int:
    """Seed Python, NumPy, and optional PyTorch RNGs and return the validated seed."""
    _validate_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    resolved_torch = resolve_torch(torch_module)
    if resolved_torch is not None:
        _seed_torch(resolved_torch, seed, deterministic_torch=deterministic_torch)

    return seed
