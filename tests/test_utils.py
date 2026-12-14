"""CPU unit tests for seeding and device/VRAM inspection utilities."""

from __future__ import annotations

import math
import os
import random
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from voice_cloning_tl.utils import (
    MIN_FINETUNE_VRAM_GB,
    DeviceInfo,
    detect_device,
    seed_everything,
    select_device,
)
from voice_cloning_tl.utils.seed import MAX_SEED


def _fake_torch(*, cuda: bool = False, name: str | None = None, vram: float | None = None) -> Any:
    calls: dict[str, list[int]] = {"manual_seed": [], "manual_seed_all": []}
    total_mem = int(vram * (1024**3)) if vram is not None else None
    return SimpleNamespace(
        manual_seed=lambda s: calls["manual_seed"].append(s),
        cuda=SimpleNamespace(
            is_available=lambda: cuda,
            manual_seed_all=lambda s: calls["manual_seed_all"].append(s),
            get_device_name=lambda _i: name,
            get_device_properties=lambda _i: SimpleNamespace(total_memory=total_mem),
        ),
        backends=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=True)),
        calls=calls,
    )


def test_seed_everything_reproducibility_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONHASHSEED", "initial")
    fake = _fake_torch(cuda=True)
    assert seed_everything(123, deterministic_torch=True, torch_module=fake) == 123
    assert os.environ["PYTHONHASHSEED"] == "123"
    py1, np1 = [random.random() for _ in range(4)], np.random.rand(4)
    seed_everything(123, deterministic_torch=True, torch_module=fake)
    assert [random.random() for _ in range(4)] == py1
    np.testing.assert_array_equal(np.random.rand(4), np1)
    assert fake.calls == {"manual_seed": [123, 123], "manual_seed_all": [123, 123]}
    assert fake.backends.cudnn.deterministic is True and fake.backends.cudnn.benchmark is False

    monkeypatch.setitem(sys.modules, "torch", None)
    assert seed_everything(MAX_SEED) == MAX_SEED
    for bad_seed in (-1, True, 2**32):
        with pytest.raises(ValueError):
            seed_everything(bad_seed)


def test_detect_device_no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake_torch(cuda=False)
    info = detect_device("auto", torch_module=fake)
    assert isinstance(info, DeviceInfo) and info.device == "cpu" and not info.cuda_available
    assert not info.supports_full_finetune and info.warning is not None
    assert select_device("auto", torch_module=fake) == "cpu"
    with pytest.raises(RuntimeError):
        detect_device("cuda", torch_module=fake)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert select_device("auto") == "cpu"


def test_detect_device_6gb_gpu() -> None:
    info = detect_device("auto", torch_module=_fake_torch(cuda=True, name="RTX 3050", vram=6.0))
    assert info.device == "cuda" and info.vram_gb == 6.0 and not info.supports_full_finetune
    assert info.warning is not None and "6.0 gb" in info.warning.lower()


def test_detect_device_16gb_gpu() -> None:
    fake = _fake_torch(cuda=True, name="Tesla T4", vram=16.0)
    info = detect_device("auto", torch_module=fake)
    assert info.device == "cuda" and math.isclose(info.vram_gb or 0.0, 16.0, abs_tol=1e-6)
    assert info.supports_full_finetune and info.warning is None
    assert select_device("cuda", torch_module=fake) == "cuda"


def test_detect_device_explicit_cpu_and_edge_cases() -> None:
    fake_16g = _fake_torch(cuda=True, name="Tesla T4", vram=16.0)
    info = detect_device("cpu", torch_module=fake_16g)
    assert info.device == "cpu" and info.cuda_available and not info.supports_full_finetune
    assert info.warning is not None and MIN_FINETUNE_VRAM_GB == 12.0

    unknown = detect_device("auto", torch_module=_fake_torch(cuda=True, name="Mock", vram=None))
    assert unknown.vram_gb is None and not unknown.supports_full_finetune
    assert unknown.warning is not None and "unknown vram" in unknown.warning.lower()
    with pytest.raises(ValueError):
        detect_device("mps", torch_module=fake_16g)
