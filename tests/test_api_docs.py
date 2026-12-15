"""Tests for scripts/gen_api_docs.py (docstring Example extraction & docs/api generation)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import gen_api_docs


def test_extract_docstring_example_parses_gdsf_and_python_fences() -> None:
    doc = '''Snap a length to the 2x grid.

    Args:
        x: Value in um.

    Example:
        ```gdsf
        import gdsfactory as gf

        gf.snap.snap_to_grid2x(1.001)
        ```

    Returns:
        Snapped value.
    '''
    desc, ex = gen_api_docs.extract_docstring_example(doc)
    assert ex == "import gdsfactory as gf\n\ngf.snap.snap_to_grid2x(1.001)"
    assert "Snap a length" in desc
    assert "Returns:" in desc
    assert "Example:" not in desc


def test_generate_api_docs_writes_index_and_module_pages(tmp_path: Path) -> None:
    pkg = tmp_path / "python/gdsfactory"
    pkg.mkdir(parents=True)
    (pkg / "demo_mod.py").write_text(
        'from gdsfactory._migration import mirrors\n\n'
        '@mirrors("gdsfactory.demo_mod.hello", review=("unused",))\n'
        'def hello(x=1):\n'
        '    """Say hello.\n\n'
        '    Example:\n'
        '        ```gdsf\n'
        '        1 + 1\n'
        '        ```\n'
        '    """\n'
        '    return x\n',
        encoding="utf-8",
    )

    changed, items = gen_api_docs.generate(root=tmp_path)
    assert len(items) == 1
    assert items[0]["example"] == "1 + 1"
    assert "docs/api/index.md" in changed
    assert "docs/api/demo_mod.md" in changed

    page = (tmp_path / "docs/api/demo_mod.md").read_text(encoding="utf-8")
    assert "```gdsf\n1 + 1\n```" in page
    assert "Under review" in page

    # Second run with --check reports no drift.
    drifted, _ = gen_api_docs.generate(root=tmp_path, check=True)
    assert drifted == []
