"""Configuration schema, validation, and YAML loader for Voice-Cloning_TL."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from voice_cloning_tl.utils.device import VALID_DEVICE_REQUESTS
from voice_cloning_tl.utils.seed import MAX_SEED

__all__ = [
    "AppConfig",
    "ConfigError",
    "DataConfig",
    "ModelConfig",
    "PathsConfig",
    "SplitConfig",
    "default_config_path",
    "load_config",
]


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or fails schema validation."""


@dataclass(frozen=True)
class PathsConfig:
    """Directory paths used across data preparation, training, and inference."""

    data_dir: Path
    raw_dir: Path
    processed_dir: Path
    outputs_dir: Path
    checkpoints_dir: Path

    def resolve(self, base_dir: str | Path) -> PathsConfig:
        """Resolve relative paths against ``base_dir``, leaving absolute paths intact."""
        root = Path(base_dir)
        resolved = {
            f.name: p if (p := getattr(self, f.name)).is_absolute() else root / p
            for f in fields(self)
        }
        return PathsConfig(**resolved)


@dataclass(frozen=True)
class SplitConfig:
    """Dataset split ratios for train, validation, and test partitions."""

    train: float
    val: float
    test: float


@dataclass(frozen=True)
class DataConfig:
    """Dataset, audio preprocessing, and split configuration."""

    dataset: str
    default_speaker: str
    sample_rate: int
    output_sample_rate: int
    mono: bool
    min_duration_sec: float
    max_duration_sec: float
    split: SplitConfig
    num_reference_clips: int


@dataclass(frozen=True)
class ModelConfig:
    """Model selection, runtime device, and license metadata."""

    name: str
    language: str
    device: str
    weights_license: str


@dataclass(frozen=True)
class AppConfig:
    """Top-level validated application configuration."""

    seed: int
    paths: PathsConfig
    data: DataConfig
    model: ModelConfig


def default_config_path() -> Path:
    """Return the path to the repository's default YAML configuration file."""
    return Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def _req(mapping: Mapping[str, Any], key: str, section: str = "") -> Any:
    if key not in mapping:
        raise ConfigError(
            f"Missing required config key '{section}.{key}'."
            if section
            else f"Missing required config key '{key}'."
        )
    return mapping[key]


def _req_map(mapping: Mapping[str, Any], key: str, section: str = "") -> Mapping[str, Any]:
    val = _req(mapping, key, section)
    if not isinstance(val, Mapping):
        name = f"{section}.{key}" if section else key
        raise ConfigError(f"Expected mapping for '{name}', got {type(val).__name__}.")
    return val


def _req_str(mapping: Mapping[str, Any], key: str, section: str = "") -> str:
    val = _req(mapping, key, section)
    if not isinstance(val, str) or not val.strip():
        name = f"{section}.{key}" if section else key
        raise ConfigError(f"Expected non-empty string for '{name}', got {val!r}.")
    return val


def _req_int(
    mapping: Mapping[str, Any],
    key: str,
    section: str = "",
    *,
    min_val: int = 1,
    max_val: int | None = None,
) -> int:
    val = _req(mapping, key, section)
    name = f"{section}.{key}" if section else key
    if isinstance(val, bool) or not isinstance(val, int):
        raise ConfigError(f"Expected integer for '{name}', got {type(val).__name__}.")
    if val < min_val or (max_val is not None and val > max_val):
        raise ConfigError(f"Expected '{name}' in [{min_val}, {max_val}], got {val}.")
    return val


def _req_pos_float(mapping: Mapping[str, Any], key: str, section: str = "") -> float:
    val = _req(mapping, key, section)
    name = f"{section}.{key}" if section else key
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or val <= 0
    ):
        raise ConfigError(f"Expected finite positive number for '{name}', got {val!r}.")
    return float(val)


def _parse_data(raw: Mapping[str, Any]) -> DataConfig:
    d = _req_map(raw, "data")
    min_dur = _req_pos_float(d, "min_duration_sec", "data")
    max_dur = _req_pos_float(d, "max_duration_sec", "data")
    if min_dur >= max_dur:
        raise ConfigError(f"Expected 'data.min_duration_sec' ({min_dur}) < max ({max_dur}).")

    s = _req_map(d, "split", "data")
    train, val, test = (
        _req_pos_float(s, "train", "data.split"),
        _req_pos_float(s, "val", "data.split"),
        _req_pos_float(s, "test", "data.split"),
    )
    if not math.isclose(train + val + test, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ConfigError(f"Expected 'data.split' ratios to sum to 1.0, got {train + val + test}.")

    mono = _req(d, "mono", "data")
    if not isinstance(mono, bool):
        raise ConfigError(f"Expected boolean for 'data.mono', got {type(mono).__name__}.")

    return DataConfig(
        dataset=_req_str(d, "dataset", "data"),
        default_speaker=_req_str(d, "default_speaker", "data"),
        sample_rate=_req_int(d, "sample_rate", "data"),
        output_sample_rate=_req_int(d, "output_sample_rate", "data"),
        mono=mono,
        min_duration_sec=min_dur,
        max_duration_sec=max_dur,
        split=SplitConfig(train=train, val=val, test=test),
        num_reference_clips=_req_int(d, "num_reference_clips", "data"),
    )


def _parse_model(raw: Mapping[str, Any]) -> ModelConfig:
    m = _req_map(raw, "model")
    device = _req_str(m, "device", "model")
    if device not in VALID_DEVICE_REQUESTS:
        allowed = ", ".join(sorted(VALID_DEVICE_REQUESTS))
        raise ConfigError(f"Invalid 'model.device' {device!r}; expected one of: {allowed}.")
    return ModelConfig(
        name=_req_str(m, "name", "model"),
        language=_req_str(m, "language", "model"),
        device=device,
        weights_license=_req_str(m, "weights_license", "model"),
    )


def load_config(path: str | Path, *, base_dir: str | Path | None = None) -> AppConfig:
    """Load, validate, and return an :class:`AppConfig` from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    if not cfg_path.is_file():
        raise ConfigError(f"Configuration path is not a file: {cfg_path}")

    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Failed to parse YAML config '{cfg_path}': {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError(f"Config root must be a mapping, got {type(raw).__name__}.")

    p = _req_map(raw, "paths")
    paths = PathsConfig(
        **{name: Path(_req_str(p, name, "paths")) for name in (f.name for f in fields(PathsConfig))}
    )
    if base_dir is not None:
        paths = paths.resolve(base_dir)

    return AppConfig(
        seed=_req_int(raw, "seed", min_val=0, max_val=MAX_SEED),
        paths=paths,
        data=_parse_data(raw),
        model=_parse_model(raw),
    )
