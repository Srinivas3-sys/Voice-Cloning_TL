"""Hardware device detection and XTTS v2 fine-tuning capability checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from voice_cloning_tl.utils._torch import resolve_torch

MIN_FINETUNE_VRAM_GB = 12.0
VALID_DEVICE_REQUESTS = frozenset({"auto", "cpu", "cuda"})

__all__ = [
    "MIN_FINETUNE_VRAM_GB",
    "VALID_DEVICE_REQUESTS",
    "DeviceInfo",
    "detect_device",
    "select_device",
]


@dataclass(frozen=True)
class DeviceInfo:
    """Resolved execution device metadata and fine-tuning readiness status."""

    device: str
    cuda_available: bool
    gpu_name: str | None
    vram_gb: float | None
    supports_full_finetune: bool
    warning: str | None


def _validate_detect_args(requested: str, min_finetune_vram_gb: float) -> None:
    """Validate requested device string and minimum VRAM threshold."""
    if not isinstance(requested, str) or requested not in VALID_DEVICE_REQUESTS:
        valid = ", ".join(sorted(VALID_DEVICE_REQUESTS))
        raise ValueError(f"requested must be one of {{{valid}}}, got {requested!r}.")

    is_valid_vram = (
        isinstance(min_finetune_vram_gb, (int, float))
        and not isinstance(min_finetune_vram_gb, bool)
        and math.isfinite(min_finetune_vram_gb)
        and min_finetune_vram_gb > 0
    )
    if not is_valid_vram:
        raise ValueError(
            f"min_finetune_vram_gb must be a finite positive number, got {min_finetune_vram_gb!r}."
        )


def _probe_cuda(torch_module: Any | None) -> tuple[bool, str | None, float | None]:
    """Inspect CUDA availability, device name, and total VRAM in GB.

    Note: Querying CUDA properties initializes the CUDA runtime (even though no
    tensors are allocated), so do not call this before forking DataLoader workers.
    """
    if torch_module is None:
        return False, None, None

    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not bool(cuda.is_available()):
        return False, None, None

    raw_name = cuda.get_device_name(0)
    gpu_name = None if raw_name is None else str(raw_name)
    props = cuda.get_device_properties(0)
    total_memory = getattr(props, "total_memory", None)
    if (
        isinstance(total_memory, (int, float))
        and not isinstance(total_memory, bool)
        and math.isfinite(total_memory)
        and total_memory > 0
    ):
        vram_gb: float | None = round(total_memory / (1024**3), 2)
    else:
        vram_gb = None
    return True, gpu_name, vram_gb


def detect_device(
    requested: str = "auto",
    *,
    torch_module: Any | None = None,
    min_finetune_vram_gb: float = MIN_FINETUNE_VRAM_GB,
) -> DeviceInfo:
    """Detect the execution device and assess XTTS v2 fine-tuning readiness.

    When CUDA is available and ``torch_module`` is real PyTorch, probing device
    properties initializes the CUDA runtime (no tensors allocated); do not call
    before forking ``DataLoader`` worker processes.
    """
    _validate_detect_args(requested, min_finetune_vram_gb)
    resolved_torch = resolve_torch(torch_module)
    cuda_available, gpu_name, vram_gb = _probe_cuda(resolved_torch)

    if requested == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested, but no CUDA device is available.")

    if requested == "cpu":
        return DeviceInfo(
            device="cpu",
            cuda_available=cuda_available,
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            supports_full_finetune=False,
            warning=(
                "CPU mode selected; CPU is unsuitable for full XTTS v2 fine-tuning. "
                "Use a cloud GPU (such as Colab or Kaggle) for full fine-tuning."
            ),
        )

    if not cuda_available:
        return DeviceInfo(
            device="cpu",
            cuda_available=False,
            gpu_name=None,
            vram_gb=None,
            supports_full_finetune=False,
            warning=(
                "CUDA is unavailable; falling back to CPU. Use a Colab or Kaggle GPU "
                "for full XTTS v2 fine-tuning."
            ),
        )

    supports_full_finetune = vram_gb is not None and vram_gb >= min_finetune_vram_gb
    warning: str | None = None
    if not supports_full_finetune:
        vram_label = f"{vram_gb} GB" if vram_gb is not None else "unknown VRAM"
        warning = (
            f"Detected GPU VRAM ({vram_label}) is below {min_finetune_vram_gb} GB; "
            "use a Colab or Kaggle 16 GB GPU for full XTTS v2 fine-tuning "
            "(local GPU remains usable for zero-shot inference & evaluation)."
        )

    return DeviceInfo(
        device="cuda",
        cuda_available=True,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        supports_full_finetune=supports_full_finetune,
        warning=warning,
    )


def select_device(requested: str = "auto", *, torch_module: Any | None = None) -> str:
    """Return the resolved execution device string ('cpu' or 'cuda')."""
    return detect_device(requested, torch_module=torch_module).device
