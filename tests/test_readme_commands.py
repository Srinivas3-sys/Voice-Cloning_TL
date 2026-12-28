"""Verify that every `python <file>.py` command documented in README.md exists."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
_PYTHON_CMD_RE = re.compile(r"\bpython3?\s+([A-Za-z0-9_./-]+\.py)\b")


def test_readme_python_commands_reference_existing_files() -> None:
    """Ensure every script path shown in README.md `python <script>.py` exists on disk."""
    readme_text = README_PATH.read_text(encoding="utf-8")
    scripts = sorted(set(_PYTHON_CMD_RE.findall(readme_text)))
    assert len(scripts) >= 4, f"Expected >= 4 documented scripts in README, found {scripts}"

    missing = [rel for rel in scripts if not (REPO_ROOT / rel).is_file()]
    assert not missing, f"README.md references missing Python files: {missing}"
