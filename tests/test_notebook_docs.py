"""Tests for scripts/gen_notebook_docs.py and docs navigation coverage."""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import gen_api_docs
import gen_notebook_docs


def _collect_nav_md_paths(nav: object) -> list[str]:
    paths: list[str] = []
    if isinstance(nav, str):
        if nav.endswith(".md"):
            paths.append(nav)
    elif isinstance(nav, list):
        for item in nav:
            paths.extend(_collect_nav_md_paths(item))
    elif isinstance(nav, dict):
        for value in nav.values():
            paths.extend(_collect_nav_md_paths(value))
    return paths


def test_generate_notebook_docs_rewrites_links_anchors_and_stages_assets(
    tmp_path: Path,
) -> None:
    nb_dir = tmp_path / "notebooks"
    nb_dir.mkdir(parents=True)
    (nb_dir / "data.json").write_text('{"ok": true}\n', encoding="utf-8")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Demo notebook\n",
                    "\n",
                    "See [section](#1.-First:-section) and [other](other.ipynb) and "
                    "[ext](https://example.com/a.ipynb).\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## 1. First: section\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ['import json\ndata = json.load(open("./data.json"))\n'],
            },
        ],
    }
    (nb_dir / "demo.ipynb").write_text(json.dumps(nb), encoding="utf-8")

    # Also test a notebook that starts with a code cell and has no H1 heading.
    no_h1 = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": ["x = 1 + 1\n"],
            }
        ],
    }
    (nb_dir / "other.ipynb").write_text(json.dumps(no_h1), encoding="utf-8")

    changed, meta = gen_notebook_docs.generate(root=tmp_path)
    assert set(meta) == {"demo", "other"}
    assert "docs/notebooks/index.md" in changed
    assert "docs/notebooks/demo.md" in changed
    assert "docs/notebooks/other.md" in changed
    assert "docs/assets/notebooks/data.json" in changed

    demo_md = (tmp_path / "docs/notebooks/demo.md").read_text(encoding="utf-8")
    assert demo_md.startswith("# Demo notebook\n")
    assert '<div class="gdsf-files" data-files="data.json" hidden></div>' in demo_md
    assert "[section](#1-first-section)" in demo_md
    assert "[other](other.md)" in demo_md
    assert "[ext](https://example.com/a.ipynb)" in demo_md
    assert '```gdsf\nimport json\ndata = json.load(open("./data.json"))\n```' in demo_md

    other_md = (tmp_path / "docs/notebooks/other.md").read_text(encoding="utf-8")
    assert other_md.startswith("# Other\n")
    assert "gdsf-files" not in other_md

    # Second run with --check reports no drift.
    drifted, _ = gen_notebook_docs.generate(root=tmp_path, check=True)
    assert drifted == []


def test_repo_generated_docs_are_in_sync() -> None:
    nb_drifted, nb_meta = gen_notebook_docs.generate(root=ROOT, check=True)
    assert nb_drifted == [], f"Run `just docs-gen`: {nb_drifted}"
    assert len(nb_meta) >= 12

    api_drifted, _ = gen_api_docs.generate(root=ROOT, check=True)
    assert api_drifted == [], f"Run `just docs-gen`: {api_drifted}"


def test_zensical_nav_covers_every_docs_page() -> None:
    config = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))
    nav_pages = _collect_nav_md_paths(config["project"]["nav"])

    # Every nav target exists and is listed at most once.
    assert len(nav_pages) == len(set(nav_pages)), (
        "Duplicate nav entries in zensical.toml"
    )
    for rel in nav_pages:
        assert (ROOT / "docs" / rel).is_file(), f"Nav entry missing on disk: docs/{rel}"

    # Every committed Markdown page under docs/ (excluding build-time status.md) is in nav.
    docs_dir = ROOT / "docs"
    disk_pages = {
        p.relative_to(docs_dir).as_posix()
        for p in docs_dir.rglob("*.md")
        if p.name != "status.md"
    }
    orphans = sorted(disk_pages - set(nav_pages))
    assert orphans == [], f"Docs pages not listed in zensical.toml nav: {orphans}"


def test_gdsf_exec_js_syntax_and_python_runtime() -> None:
    js_path = ROOT / "docs/javascripts/gdsf-exec.js"
    js_text = js_path.read_text(encoding="utf-8")

    # Ensure RUNTIME has no unescaped backticks breaking the JS template literal
    # and contains valid Python syntax.
    match = re.search(r"const RUNTIME = String\.raw`(.*?)`;", js_text, re.DOTALL)
    assert match is not None, "RUNTIME template literal not found in gdsf-exec.js"
    runtime_py = match.group(1)
    assert "`" not in runtime_py, "Unescaped backtick inside RUNTIME template literal"
    ast.parse(runtime_py, filename="gdsf-exec.js:RUNTIME")

    node = shutil.which("node")
    if node:
        proc = subprocess.run(
            [node, "--check", str(js_path)], capture_output=True, text=True
        )
        assert proc.returncode == 0, f"node --check failed:\n{proc.stderr}"
