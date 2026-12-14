"""CPU unit tests for YAML configuration loading, validation, and path resolution."""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
import yaml

from voice_cloning_tl.config import (
    AppConfig,
    ConfigError,
    DataConfig,
    ModelConfig,
    PathsConfig,
    SplitConfig,
    default_config_path,
    load_config,
)


def _valid_raw() -> dict[str, Any]:
    raw = yaml.safe_load(default_config_path().read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return copy.deepcopy(raw)


def _write_yaml(path: Path, payload: Any) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_load_default_config() -> None:
    cfg = load_config(default_config_path())
    assert isinstance(cfg, AppConfig) and cfg.seed == 42
    assert cfg.paths == PathsConfig(
        Path("data"),
        Path("data/raw"),
        Path("data/processed"),
        Path("outputs"),
        Path("checkpoints"),
    )
    assert cfg.data == DataConfig(
        "cmu_arctic",
        "slt",
        22050,
        24000,
        True,
        1.5,
        11.0,
        SplitConfig(0.8, 0.1, 0.1),
        3,
    )
    assert cfg.model == ModelConfig(
        "tts_models/multilingual/multi-dataset/xtts_v2",
        "en",
        "auto",
        "CPML-1.0.0-non-commercial",
    )
    with pytest.raises(FrozenInstanceError):
        cfg.seed = 7  # type: ignore[misc]


def test_paths_resolve_and_base_dir(tmp_path: Path) -> None:
    abs_out, base = tmp_path / "shared_outputs", tmp_path / "workspace"
    raw = _valid_raw()
    raw["paths"]["outputs_dir"] = str(abs_out)
    cfg = load_config(_write_yaml(tmp_path / "cfg.yaml", raw), base_dir=base)
    assert cfg.paths.data_dir == base / "data"
    assert cfg.paths.raw_dir == base / "data/raw"
    assert cfg.paths.outputs_dir == abs_out
    assert not base.exists()


def test_load_config_missing_file_and_missing_key(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
    raw = _valid_raw()
    raw.pop("model")
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "missing_key.yaml", raw))


def test_load_config_wrong_type(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["data"]["sample_rate"] = True
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "wrong_type.yaml", raw))
    raw = _valid_raw()
    raw["model"]["device"] = "mps"
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "bad_device.yaml", raw))


def test_load_config_bad_split_sum(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["data"]["split"] = {"train": 0.8, "val": 0.1, "test": 0.2}
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "bad_split.yaml", raw))


def test_load_config_bad_durations(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["data"]["min_duration_sec"] = 12.0
    raw["data"]["max_duration_sec"] = 11.0
    with pytest.raises(ConfigError):
        load_config(_write_yaml(tmp_path / "bad_dur.yaml", raw))


def test_load_config_bad_seed(tmp_path: Path) -> None:
    for bad_seed in (-1, 2**32):
        raw = _valid_raw()
        raw["seed"] = bad_seed
        with pytest.raises(ConfigError):
            load_config(_write_yaml(tmp_path / f"bad_seed_{bad_seed}.yaml", raw))
