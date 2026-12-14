"""Internal helpers for optional lazy PyTorch imports."""

from __future__ import annotations

from typing import Any


def resolve_torch(torch_module: Any | None) -> Any | None:
    """Return the provided torch module or attempt a lazy import."""
    if torch_module is not None:
        return torch_module
    try:
        import torch
    except ImportError:
        return None
    return torch
