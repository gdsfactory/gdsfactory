#!/usr/bin/env python3
"""Generate zensical notebook pages (`docs/notebooks/*.md`) from `notebooks/*.ipynb`.

Every standalone SDK notebook in `notebooks/` is rendered into a Markdown page
under `docs/notebooks/` whose code cells are emitted as executable ```` ```gdsf ````
fences so `docs/javascripts/gdsf-exec.js` runs them live in Pyodide/WebAssembly
and `just docs-exec-check` verifies them natively. Any non-notebook data files
living alongside the notebooks (for example `spine_catalogue.json`) are staged
into `docs/assets/notebooks/` and declared on pages that reference them so the
browser runtime preloads them into Pyodide's working directory.

    python scripts/gen_notebook_docs.py          # write docs/notebooks/ + assets
    python scripts/gen_notebook_docs.py --check  # exit 1 on drift

Run as part of `just docs-gen`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = ROOT / "notebooks"
OUT_DIR = ROOT / "docs/notebooks"
ASSETS_DIR = ROOT / "docs/assets/notebooks"

_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
_LINK_RE = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)(\))")

NOTEBOOK_GROUPS: list[tuple[str, str, list[str]]] = [
    (
        "Tutorials & Walkthroughs",
        "Hands-on introductions to declaring cells, references, routing, rendering, and GDS I/O.",
        [
            "getting-started",
            "compose-and-route",
            "quickstart",
        ],
    ),
    (
        "Routing & Spine Materializers",
        "Spine planners and `@gf.materializer` passes, from single-instance placers to Manhattan, non-Manhattan, asymmetric, and electrical sweeps.",
        [
            "planners-and-materializers",
            "routing-materializers-vs-route-bundle",
            "routing_tour",
            "manhattan",
            "nonmanhattan",
            "asymmetric_routing",
            "asymmetric_routing_eli5",
            "asymmetric_connect",
            "electrical",
        ],
    ),
    (
        "Geometry & Layout Topics",
        "Focused deep-dives into band-based cross-sections, tiled dummy fill, and off-grid geometry.",
        [
            "cross_sections",
            "dummy_fill",
            "offgrid",
            "all_angle",
        ],
    ),
    (
        "Advanced Topics",
        "Concepts that build on the rest: parameter validation with derived defaults, units and predicates.",
        [
            "validate",
        ],
    ),
]

NOTEBOOK_TITLES: dict[str, str] = {
    "getting-started": "Getting started",
    "compose-and-route": "Compose and route",
    "quickstart": "gdsfactory10 quickstart",
    "validate": "Validate scalars, containers and arrays",
    "planners-and-materializers": "Planners and materializers",
    "routing-materializers-vs-route-bundle": "Routing: materializers versus `route_bundle*`",
    "routing_tour": "Routing: the single-instance placers",
    "manhattan": "Manhattan routing",
    "nonmanhattan": "Non-Manhattan materialization",
    "asymmetric_routing": "Asymmetric cross-sections and routing",
    "electrical": "Single-layer electrical routing: polygons on spines",
    "cross_sections": "Cross-sections",
    "dummy_fill": "Dummy fill: tiling a shared cell over a region",
    "offgrid": "Off-grid references, ports and cells",
    "all_angle": "All-angle layout without cracks: a tutorial",
}

NOTEBOOK_SUMMARIES: dict[str, str] = {
    "getting-started": "Declare cells, inspect caching, extrude cross-sections, use `gf.components`, render layouts, and write GDS.",
    "compose-and-route": "Compose hierarchies with references and ports, route waveguides, add pins/padding, run booleans, and inspect netlists.",
    "quickstart": "End-to-end walkthrough of cells, references, routing, pins/padding, booleans, rendering, and GDS I/O.",
    "validate": "Derive defaults and check factory parameters, nested containers, NumPy sweeps and optional JAX inputs.",
    "planners-and-materializers": "Plan spines with `gf.routing.plan`, then materialize them with built-in materializers or custom passes and `@gf.materializer`.",
    "routing-materializers-vs-route-bundle": "Compare the one-call `route_bundle*` routers with spine planners plus `@gf.materializer` passes.",
    "routing_tour": "Single-instance spine materializer passes: bends, tapers, straights, crossings, non-Manhattan turns, and handed cells.",
    "manhattan": "Compose spine materializer passes over a catalogue of Manhattan spines (`spine_catalogue.json`).",
    "nonmanhattan": "All-angle bends, tapers, S-bends, and off-grid non-Manhattan materialization.",
    "asymmetric_routing": "Asymmetric cross-sections and keeping off-centre bands continuous through turns.",
    "asymmetric_routing_eli5": "Use the starting port to keep the stripe connected when drawing a straight or placing a bend backwards.",
    "asymmetric_connect": "Compare port flags, the explicit mirror argument and the actual placement for every pair of straight ends.",
    "electrical": "Single-layer electrical polygon sweeps and bounded slope tapers on spines.",
    "cross_sections": "Band profiles, extrusion, layer-stack cross-section plots, and transitions.",
    "dummy_fill": "Tile a shared fill cell over a region with keep-outs, spacing, and array references.",
    "offgrid": "Off-grid references, ports, and `flatten_to_grid` behaviour.",
    "all_angle": "Tutorial: `add_ref`, `add_ref_off_grid`, `add_port` and `connect` on and off the grid, when references bake across three levels, and an all-angle bundle measured crack-free.",
}


class _Cell(TypedDict, total=False):
    source: str | list[str]
    cell_type: str


class _Notebook(TypedDict):
    cells: list[_Cell]


class _Meta(TypedDict):
    title: str
    code_cells: int
    assets: list[str]
    source: str


def _cell_source(cell: _Cell) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return str(src)


def _markdown_slug(heading: str) -> str:
    """Match Python-Markdown's `toc` extension default slugify algorithm."""
    text = heading.replace("`", "").strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[-\s]+", "-", text).strip("-")


def _jupyter_slug(heading: str) -> str:
    """Match JupyterLab's heading anchor algorithm (spaces -> `-`, keep case/punct)."""
    return re.sub(r"\s+", "-", heading.replace("`", "").strip())


def _collect_anchor_map(nb: _Notebook) -> dict[str, str]:
    """Map Jupyter-style in-page heading anchors to Python-Markdown `toc` slugs."""
    mapping: dict[str, str] = {}
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "markdown":
            continue
        for match in _HEADING_RE.finditer(_cell_source(cell)):
            heading = match.group(1)
            j_slug = _jupyter_slug(heading)
            m_slug = _markdown_slug(heading)
            if j_slug != m_slug:
                mapping[j_slug] = m_slug
    return mapping


def _rewrite_notebook_links(markdown: str, anchor_map: dict[str, str]) -> str:
    """Rewrite relative `foo.ipynb` links to `foo.md` and Jupyter anchors to `toc` slugs."""

    def repl(match: re.Match[str]) -> str:
        prefix, target, suffix = match.groups()
        if target.startswith(("http://", "https://", "mailto:")):
            return match.group(0)
        if target.startswith("#"):
            mapped = anchor_map.get(target[1:])
            return f"{prefix}#{mapped}{suffix}" if mapped else match.group(0)
        path_part, sep, anchor = target.partition("#")
        if path_part.endswith(".ipynb"):
            path_part = path_part[:-6] + ".md"
            return f"{prefix}{path_part}{sep}{anchor}{suffix}"
        return match.group(0)

    return _LINK_RE.sub(repl, markdown)


def _extract_title(nb: _Notebook, stem: str) -> tuple[str, bool]:
    """Return `(title, has_h1_in_first_markdown)`."""
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "markdown":
            continue
        text = _cell_source(cell)
        match = _H1_RE.search(text)
        if match:
            return match.group(1).strip(), idx == 0
        break
    fallback = NOTEBOOK_TITLES.get(
        stem, stem.replace("-", " ").replace("_", " ").title()
    )
    return fallback, False


def _detect_sidecar_files(nb: _Notebook, available_assets: list[str]) -> list[str]:
    """Return sidecar asset filenames referenced by any code cell in `nb`."""
    if not available_assets:
        return []
    combined = "\n".join(
        _cell_source(c) for c in nb.get("cells", []) if c.get("cell_type") == "code"
    )
    return [name for name in available_assets if name in combined]


def _code_fence(code: str) -> str:
    """Wrap `code` in a `gdsf` fence, widening backticks if the body contains them."""
    fence = "```"
    while fence in code:
        fence += "`"
    body = code.rstrip("\n")
    return f"{fence}gdsf\n{body}\n{fence}"


def render_notebook(
    nb_path: Path,
    nb: _Notebook,
    *,
    available_assets: list[str],
) -> tuple[str, str, list[str], int]:
    """Render one `.ipynb` into Markdown.

    Returns `(title, markdown_text, referenced_assets, code_cell_count)`.
    """
    stem = nb_path.stem
    title, has_h1 = _extract_title(nb, stem)
    referenced = _detect_sidecar_files(nb, available_assets)
    anchor_map = _collect_anchor_map(nb)

    parts: list[str] = []
    files_tag = (
        f'<div class="gdsf-files" data-files="{",".join(referenced)}" hidden></div>'
        if referenced
        else ""
    )

    h1_seen = False
    if not has_h1:
        parts.append(f"# {title}")
        if files_tag:
            parts.append(files_tag)
            files_tag = ""
        h1_seen = True

    code_cells = 0
    for cell in nb.get("cells", []):
        ctype = cell.get("cell_type")
        source = _cell_source(cell).strip("\n")
        if not source.strip():
            continue
        if ctype == "markdown":
            md = _rewrite_notebook_links(source, anchor_map)
            if not h1_seen:
                match = _H1_RE.search(md)
                if match:
                    if files_tag:
                        before = md[: match.end()].rstrip()
                        after = md[match.end() :].lstrip("\n")
                        md = f"{before}\n\n{files_tag}"
                        if after:
                            md = f"{md}\n\n{after}"
                        files_tag = ""
                    h1_seen = True
            parts.append(md)
        elif ctype == "code":
            code_cells += 1
            parts.append(_code_fence(source))

    if files_tag:
        parts.append(files_tag)

    return title, "\n\n".join(parts).rstrip() + "\n", referenced, code_cells


def render_index(meta: dict[str, _Meta]) -> str:
    """Render `docs/notebooks/index.md` with grouped cards matching the sidebar."""
    total_cells = sum(item["code_cells"] for item in meta.values())
    lines = [
        "# SDK notebooks",
        "",
        "*Generated from [`notebooks/`](https://github.com/gdsfactory/gdsfactory/tree/main/notebooks) by `scripts/gen_notebook_docs.py` (`just docs-gen`); do not edit by hand.*",
        "",
        f"**{len(meta)} interactive notebooks** ({total_cells} executable cells) covering tutorials, "
        "spine-materializer routing, cross-sections, dummy fill, off-grid geometry, and parameter validation. "
        "Every notebook runs directly in your browser against the real `gdsfactory10` SDK compiled to WebAssembly, "
        "and is checked natively by `just notebooks-check` and `just docs-exec-check`.",
        "",
        '!!! tip "Running locally"',
        "",
        "    The source `.ipynb` files live in [`notebooks/`](https://github.com/gdsfactory/gdsfactory/tree/main/notebooks) with outputs cleared in git. Run them locally in Jupyter or validate every notebook with `just notebooks-check`.",
        "",
    ]

    placed: set[str] = set()
    groups: list[tuple[str, str, list[str]]] = list(NOTEBOOK_GROUPS)
    remaining = sorted(
        stem
        for stem in meta
        if stem not in {s for _, _, stems in groups for s in stems}
    )
    if remaining:
        groups.append(
            ("More notebooks", "Additional standalone SDK notebooks.", remaining)
        )

    for group_title, group_desc, stems in groups:
        present = [s for s in stems if s in meta]
        if not present:
            continue
        lines.append(f"## {group_title}")
        lines.append("")
        lines.append(group_desc)
        lines.append("")
        lines.append('<div class="grid cards" markdown>')
        lines.append("")
        for stem in present:
            placed.add(stem)
            info = meta[stem]
            title = NOTEBOOK_TITLES.get(stem, info["title"])
            summary = NOTEBOOK_SUMMARIES.get(
                stem, f"{info['code_cells']} runnable cells."
            )
            lines.append(f"-   **[{title}]({stem}.md)**")
            lines.append("")
            lines.append("    ---")
            lines.append("")
            lines.append(f"    {summary}")
            lines.append("")
        lines.append("</div>")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate(
    *,
    root: Path = ROOT,
    notebooks_dir: Path | None = None,
    out_dir: Path | None = None,
    assets_dir: Path | None = None,
    check: bool = False,
) -> tuple[list[str], dict[str, _Meta]]:
    """Generate `docs/notebooks/*.md` and stage `docs/assets/notebooks/*`.

    Returns `(changed_relpaths, notebook_metadata)`.
    """
    nb_dir = notebooks_dir if notebooks_dir is not None else root / "notebooks"
    md_dir = out_dir if out_dir is not None else root / "docs/notebooks"
    stage_dir = assets_dir if assets_dir is not None else root / "docs/assets/notebooks"

    sidecars = sorted(
        p
        for p in nb_dir.iterdir()
        if p.is_file()
        and p.suffix not in {".ipynb", ".md"}
        and not p.name.startswith(".")
    )
    available_assets = [p.name for p in sidecars]

    expected_md: dict[str, str] = {}
    meta: dict[str, _Meta] = {}
    used_assets: set[str] = set()

    for nb_path in sorted(nb_dir.glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        title, content, referenced, code_cells = render_notebook(
            nb_path, nb, available_assets=available_assets
        )
        expected_md[f"{nb_path.stem}.md"] = content
        meta[nb_path.stem] = {
            "title": title,
            "code_cells": code_cells,
            "assets": referenced,
            "source": nb_path.name,
        }
        used_assets.update(referenced)

    expected_md["index.md"] = render_index(meta)

    changed: list[str] = []
    if not check:
        md_dir.mkdir(parents=True, exist_ok=True)
        if used_assets:
            stage_dir.mkdir(parents=True, exist_ok=True)

    for filename, content in sorted(expected_md.items()):
        target = md_dir / filename
        rel = (
            target.relative_to(root).as_posix()
            if target.is_relative_to(root)
            else str(target)
        )
        if not target.exists() or target.read_text(encoding="utf-8") != content:
            changed.append(rel)
            if not check:
                target.write_text(content, encoding="utf-8")

    if md_dir.is_dir():
        for existing in sorted(md_dir.glob("*.md")):
            if existing.name not in expected_md:
                rel = (
                    existing.relative_to(root).as_posix()
                    if existing.is_relative_to(root)
                    else str(existing)
                )
                changed.append(rel)
                if not check:
                    existing.unlink()

    # Stage referenced sidecar data assets for browser Pyodide loading.
    for asset in sidecars:
        if asset.name not in used_assets:
            continue
        target = stage_dir / asset.name
        rel = (
            target.relative_to(root).as_posix()
            if target.is_relative_to(root)
            else str(target)
        )
        data = asset.read_bytes()
        if not target.exists() or target.read_bytes() != data:
            changed.append(rel)
            if not check:
                target.write_bytes(data)

    if stage_dir.is_dir():
        for existing in sorted(stage_dir.iterdir()):
            if existing.is_file() and existing.name not in used_assets:
                rel = (
                    existing.relative_to(root).as_posix()
                    if existing.is_relative_to(root)
                    else str(existing)
                )
                changed.append(rel)
                if not check:
                    existing.unlink()

    return changed, meta


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if docs/notebooks/ or docs/assets/notebooks/ is out of date.",
    )
    args = parser.parse_args(argv)

    changed, meta = generate(check=args.check)
    total_cells = sum(item["code_cells"] for item in meta.values())
    if args.check:
        if changed:
            print(
                f"gen_notebook_docs: {len(changed)} file(s) out of date: {', '.join(changed)}",
                file=sys.stderr,
            )
            return 1
        print(f"gen_notebook_docs: ok ({len(meta)} notebooks, {total_cells} cells)")
        return 0

    print(
        f"gen_notebook_docs: {len(meta)} notebooks ({total_cells} cells), "
        f"{len(changed)} file(s) updated"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
