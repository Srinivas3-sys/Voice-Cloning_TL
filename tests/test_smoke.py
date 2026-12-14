"""Day 1 smoke tests for Voice-Cloning_TL package, configuration, and repository metadata."""

import math
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    import tomli as tomllib

import voice_cloning_tl

REPO_ROOT = Path(__file__).resolve().parents[1]


def _is_real_number(value: object) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@pytest.fixture(scope="module")
def default_config() -> dict[str, Any]:
    """Load and return the parsed default YAML configuration."""
    config_path = REPO_ROOT / "configs" / "default.yaml"
    assert config_path.is_file(), f"Missing config file: {config_path}"
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    assert isinstance(loaded, dict)
    return loaded


def test_package_import_and_version() -> None:
    """Verify voice_cloning_tl exposes a valid X.Y.Z __version__ string."""
    version = voice_cloning_tl.__version__
    assert isinstance(version, str)
    assert version != ""
    assert re.fullmatch(r"\d+\.\d+\.\d+", version) is not None


def test_default_config_top_level_and_seed(default_config: dict[str, Any]) -> None:
    """Verify required top-level keys and integer seed in default.yaml."""
    required_keys = {"seed", "paths", "data", "model"}
    assert required_keys.issubset(default_config.keys())

    seed = default_config["seed"]
    assert isinstance(seed, int) and not isinstance(seed, bool)
    assert seed >= 0

    for section in ("paths", "data", "model"):
        assert isinstance(default_config[section], dict)

    model = default_config["model"]
    for key in ("name", "language", "device"):
        assert isinstance(model.get(key), str) and model[key]
    assert model.get("weights_license") == "CPML-1.0.0-non-commercial"


def test_default_config_data_settings(default_config: dict[str, Any]) -> None:
    """Verify data split ratios, sample rate, and duration bounds in default.yaml."""
    data = default_config["data"]
    assert data["dataset"] == "cmu_arctic"
    assert isinstance(data["default_speaker"], str) and data["default_speaker"]
    assert data["mono"] is True

    num_ref = data["num_reference_clips"]
    assert isinstance(num_ref, int) and not isinstance(num_ref, bool) and num_ref > 0

    split = data["split"]
    assert isinstance(split, dict)

    split_keys = ("train", "val", "test")
    for key in split_keys:
        assert key in split
        value = split[key]
        assert _is_real_number(value)
        assert value > 0

    total_split = sum(split[key] for key in split_keys)
    assert math.isclose(total_split, 1.0, rel_tol=0.0, abs_tol=1e-9)

    sample_rate = data["sample_rate"]
    assert isinstance(sample_rate, int) and not isinstance(sample_rate, bool)
    assert sample_rate == 22050

    output_sample_rate = data["output_sample_rate"]
    assert isinstance(output_sample_rate, int) and not isinstance(output_sample_rate, bool)
    assert output_sample_rate == 24000

    min_dur = data["min_duration_sec"]
    max_dur = data["max_duration_sec"]
    assert _is_real_number(min_dur)
    assert _is_real_number(max_dur)
    assert 0 < min_dur < max_dur


def test_default_config_paths_are_relative(default_config: dict[str, Any]) -> None:
    """Verify all configured paths in default.yaml are non-empty relative paths."""
    paths = default_config["paths"]
    assert paths
    for key, raw_path in paths.items():
        assert isinstance(raw_path, str) and raw_path, f"Invalid path for {key!r}: {raw_path!r}"
        assert not Path(raw_path).is_absolute(), f"Path {key!r} must be relative: {raw_path!r}"


def test_gitignore_required_entries() -> None:
    """Verify .gitignore exists and ignores datasets, audio, checkpoints, outputs, and env."""
    gitignore_path = REPO_ROOT / ".gitignore"
    assert gitignore_path.is_file(), f"Missing .gitignore: {gitignore_path}"

    entries = {
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    expected_entries = {
        "*.wav",
        "*.mp3",
        "*.flac",
        "*.pth",
        "*.pt",
        "*.ckpt",
        "*.safetensors",
        "/data/",
        "/datasets/",
        "/models/",
        "/checkpoints/",
        "/outputs/",
        "/runs/",
        "/logs/",
        "/tensorboard/",
        ".venv/",
        ".env",
    }
    missing = expected_entries - entries
    assert not missing, f"Missing .gitignore entries: {sorted(missing)}"

    unanchored_src_collisions = {"data/", "models/"} & entries
    assert not unanchored_src_collisions, (
        f"Unanchored entries would hide src packages: {sorted(unanchored_src_collisions)}"
    )


def test_pyproject_metadata_matches_package() -> None:
    """Verify pyproject.toml parses with tomllib and matches package metadata."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file(), f"Missing pyproject.toml: {pyproject_path}"

    with pyproject_path.open("rb") as handle:
        pyproject = tomllib.load(handle)

    project = pyproject["project"]
    assert project["name"] == "voice-cloning-tl"
    assert project["version"] == voice_cloning_tl.__version__
