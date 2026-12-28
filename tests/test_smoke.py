"""Day 1 smoke tests for the lean Voice Cloning & Speech Synthesis Studio scaffold."""

from __future__ import annotations

import re
from pathlib import Path

import voice_studio

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_version() -> None:
    """Verify voice_studio exposes a semantic X.Y.Z __version__."""
    assert re.fullmatch(r"\d+\.\d+\.\d+", voice_studio.__version__)


def test_pyproject_dependencies_and_tts_pins() -> None:
    """Verify pyproject.toml declares studio dependencies and verified [tts] pins."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = {re.split(r"[><=~!;\s]+", dep)[0] for dep in data["project"]["dependencies"]}
    assert {"numpy", "librosa", "soundfile", "matplotlib", "noisereduce", "gradio"} <= deps

    tts_deps = data["project"]["optional-dependencies"]["tts"]
    assert any(d.startswith("six>=") for d in tts_deps)
    assert "transformers~=5.18.0" in tts_deps


def test_gitignore_and_readme_safety_rules() -> None:
    """Verify .gitignore protects artifacts/secrets and code/docs uphold CPML safety rules."""
    ignore_lines = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for required in ("/data/", "*.wav", "*.pth", ".env"):
        assert required in ignore_lines
    assert all("voice_studio" not in line for line in ignore_lines)

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "CPML" in readme and "non-commercial" in readme.lower()
    assert "consent" in readme.lower()

    # Interactive Colab notebook CPML gating is validated via AST in tests/test_notebook.py.
    code_files = [
        *REPO_ROOT.glob("*.py"),
        *(REPO_ROOT / "voice_studio").rglob("*.py"),
    ]
    for code_file in code_files:
        text = code_file.read_text(encoding="utf-8")
        assert not re.search(
            r"""(COQUI_TOS_AGREED\s*=|environ\s*\[\s*["']COQUI_TOS_AGREED["']\s*\]\s*=|setdefault\s*\(\s*["']COQUI_TOS_AGREED|putenv\s*\(\s*["']COQUI_TOS_AGREED)""",
            text,
        )
