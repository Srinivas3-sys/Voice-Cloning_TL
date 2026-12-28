"""Offline structural, AST, and CPML-safety tests for the Day 8 Colab notebook."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "colab_voice_cloning.ipynb"


def _strip_magics(source: str) -> str:
    """Drop Colab shell/magic lines (`!` or `%`) so Python code compiles with ast.parse."""
    kept = [line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))]
    return "\n".join(kept)


def _validate_nbformat_v4_schema(nb: dict[str, Any]) -> None:
    """Validate nbformat v4 structure strictly offline (and via nbformat if installed)."""
    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("nbformat_minor"), int) and nb["nbformat_minor"] >= 0
    assert isinstance(nb.get("metadata"), dict)
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) == 9

    seen_ids: set[str] = set()
    for cell in cells:
        assert isinstance(cell, dict)
        cell_type = cell.get("cell_type")
        assert cell_type in {"markdown", "code"}
        cell_id = cell.get("id")
        assert isinstance(cell_id, str) and cell_id and cell_id not in seen_ids
        seen_ids.add(cell_id)
        assert isinstance(cell.get("metadata"), dict)
        src = cell.get("source")
        assert isinstance(src, list) and all(isinstance(line, str) for line in src)
        if cell_type == "code":
            assert cell.get("outputs") == []
            assert cell.get("execution_count") is None

    if importlib.util.find_spec("nbformat") is not None:
        import nbformat

        nbformat.validate(nbformat.from_dict(nb))


def _contains_cpml_target(node: ast.AST) -> bool:
    """Return True if an AST subtree references COQUI_TOS_AGREED."""
    return any(
        isinstance(child, ast.Constant) and child.value == "COQUI_TOS_AGREED"
        for child in ast.walk(node)
    )


def test_colab_notebook_schema_clean_outputs_and_ast_compile() -> None:
    """Verify valid nbformat v4 JSON, no stored outputs, and valid Python AST in code cells."""
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw)
    _validate_nbformat_v4_schema(nb)

    expected_types = [
        "markdown",
        "code",
        "code",
        "code",
        "code",
        "code",
        "code",
        "code",
        "markdown",
    ]
    assert [cell["cell_type"] for cell in nb["cells"]] == expected_types

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(_strip_magics(source))


def test_colab_notebook_cell_order_and_cpml_interactive_guard() -> None:
    """Verify required cell order and ensure COQUI_TOS_AGREED is gated by 'I agree' input."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in nb["cells"]]

    # 1. Intro markdown: unverified status, CPML, consent
    intro = sources[0].lower()
    assert "unverified until run on colab t4" in intro
    assert "cpml" in intro and "consent" in intro

    # 2. GPU check
    assert "!nvidia-smi" in sources[1] and "torch.cuda.is_available()" in sources[1]

    # 3. Clone fork & pinned install
    assert "REPO_URL" in sources[2] and 'pip install -q -e ".[tts]"' in sources[2]
    assert "Restart session" in sources[2]

    # 4. License cell & repo-wide notebook CPML guard: COQUI_TOS_AGREED assigned ONLY
    # inside an If body gated by input() + "I agree" (never top-level or in orelse).
    for nb_path in sorted((NOTEBOOK_PATH.parent).glob("*.ipynb")):
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb_data["cells"]):
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            tree = ast.parse(_strip_magics(src))
            if nb_path == NOTEBOOK_PATH and idx == 3:
                top_assigns = [
                    stmt
                    for stmt in tree.body
                    if isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign))
                    and _contains_cpml_target(stmt)
                ]
                assert not top_assigns, "COQUI_TOS_AGREED must not be assigned unconditionally"
                if_nodes = [stmt for stmt in tree.body if isinstance(stmt, ast.If)]
                assert len(if_nodes) >= 1
                assert any(
                    any(_contains_cpml_target(stmt) for stmt in node.body)
                    and not any(_contains_cpml_target(stmt) for stmt in node.orelse)
                    and any(
                        isinstance(c, ast.Constant) and c.value == "I agree"
                        for c in ast.walk(node.test)
                    )
                    for node in if_nodes
                )
                assert "input(" in src
            else:
                assert not _contains_cpml_target(tree), (
                    f"{nb_path.name} cell {idx} must not reference COQUI_TOS_AGREED"
                )

    # 5. Upload + Mel-spectrogram preview
    assert "google.colab" in sources[4] and "files.upload()" in sources[4]
    assert "compute_mel_spectrogram" in sources[4] and "plot_mel_spectrogram" in sources[4]

    # 6 & 7. Text + Synthesis with synthesize_long, separate load/gen RTF, Audio & download
    assert "split_sentences" in sources[5]
    assert "XTTSCloner" in sources[6] and "synthesize_long" in sources[6]
    assert "load=" in sources[6] and "generation RTF=" in sources[6]
    assert "files.download" in sources[6]

    # 8. Side-by-side comparison with shared vmin/vmax
    assert "compute_mel_spectrogram" in sources[7]
    assert "vmin=vmin" in sources[7] and "vmax=vmax" in sources[7]

    # 9. Troubleshooting markdown
    trouble = sources[8].lower()
    for term in ("transformers", "torchcodec", "out of gpu memory", "noisy", "long text"):
        assert term in trouble
