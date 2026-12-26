#!/usr/bin/env python3
"""Generate zensical API reference pages (`docs/api/*.md`) from `@mirrors` docstrings.

Every `@mirrors(...)`-decorated callable under `python/gdsfactory/` is grouped
into a module/subpackage page under `docs/api/`. If its docstring contains an
`Example:` (or `Examples:`) section with a fenced ```` ```gdsf ```` or
```` ```python ```` block, that example is emitted as an executable
```` ```gdsf ```` fence so `docs/javascripts/gdsf-exec.js` renders it as an
editable Pyodide cell and `just docs-exec-check` verifies it natively.

    python scripts/gen_api_docs.py            # write docs/api/*.md
    python scripts/gen_api_docs.py --check    # exit 1 on drift
    python scripts/gen_api_docs.py --missing  # list callables without an Example

Run as part of `just docs-gen`.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import re
import sys
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parent.parent
API_DIR = ROOT / "docs/api"

_EXAMPLE_HEADING_RE = re.compile(r"^Examples?:\s*$", re.MULTILINE)
_FENCE_RE = re.compile(
    r"^```(?:gdsf|python)[^\n]*\n(.*?)^```\s*$", re.DOTALL | re.MULTILINE
)
_NEXT_SECTION_RE = re.compile(
    r"^(?:Args|Arguments|Parameters|Returns|Yields|Raises|Notes?|See Also|References|Attributes|Warnings?):\s*$",
    re.MULTILINE,
)

# Private top-level implementation modules grouped into `docs/api/core.md`.
_CORE_FILES = {
    "_cell.py",
    "_deprecation.py",
    "_kcl.py",
    "_show.py",
    "_xsection.py",
}

PAGE_TITLES: dict[str, str] = {
    "core": "Core (`cell`, `show`, `xsection`)",
    "add_padding": "add_padding",
    "add_pins": "add_pins",
    "add_ports": "add_ports",
    "boolean": "boolean",
    "component": "component",
    "component_layout": "component_layout",
    "config": "config",
    "cross_section": "cross_section",
    "difftest": "difftest",
    "export": "export",
    "functions": "functions",
    "get_factories": "get_factories",
    "get_netlist": "get_netlist",
    "grid": "grid",
    "install": "install",
    "labels": "labels",
    "name": "name",
    "pack": "pack",
    "path": "path",
    "pdk": "pdk",
    "port": "port",
    "read": "read",
    "routing": "Legacy · gdsfactory9 routers",
    "schematic": "schematic",
    "serialization": "serialization",
    "snap": "snap",
    "symbols": "symbols",
    "technology": "technology",
    "utils": "utils",
    "write_cells": "write_cells",
}

API_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Core & Components",
        [
            "core",
            "component",
            "component_layout",
            "port",
            "path",
            "cross_section",
            "name",
        ],
    ),
    (
        "Routing",
        ["routing"],
    ),
    (
        "Geometry & Layout Utilities",
        [
            "boolean",
            "functions",
            "grid",
            "pack",
            "snap",
            "add_padding",
            "add_pins",
            "add_ports",
            "labels",
        ],
    ),
    (
        "PDK, Technology & Schematics",
        ["pdk", "technology", "get_factories", "get_netlist", "schematic", "symbols"],
    ),
    (
        "I/O & Serialization",
        ["read", "export", "write_cells", "serialization"],
    ),
    (
        "Testing, Config & Misc",
        ["difftest", "config", "install", "utils"],
    ),
]


def extract_docstring_example(docstring: str | None) -> tuple[str, str | None]:
    """Split a docstring into `(description, example_code)`.

    Recognizes an `Example:` or `Examples:` section containing a fenced
    ```` ```gdsf ```` or ```` ```python ```` code block. Dedents the code block
    and strips the `Example:` section from the returned description.
    """
    if not docstring:
        return "", None
    clean = inspect.cleandoc(docstring)
    m_head = _EXAMPLE_HEADING_RE.search(clean)
    if not m_head:
        return clean, None

    before = clean[: m_head.start()].rstrip()
    after_heading = clean[m_head.end() :]
    m_next = _NEXT_SECTION_RE.search(after_heading)
    if m_next:
        section_body = after_heading[: m_next.start()]
        tail = after_heading[m_next.start() :].lstrip()
    else:
        section_body = after_heading
        tail = ""

    dedented = inspect.cleandoc(section_body)
    m_fence = _FENCE_RE.search(dedented)
    if not m_fence:
        return clean, None

    example = m_fence.group(1).strip("\n")
    desc = f"{before}\n\n{tail}".strip() if tail else before
    return desc, example


def _eval_seq(node: ast.AST | None) -> list[str]:
    if node is None:
        return []
    try:
        val = ast.literal_eval(node)
    except (SyntaxError, ValueError):
        return []
    if isinstance(val, (list, tuple, set, frozenset)):
        return [str(x) for x in val]
    return []


def _eval_dict(node: ast.AST | None) -> dict[str, str]:
    if node is None:
        return {}
    try:
        val = ast.literal_eval(node)
    except (SyntaxError, ValueError):
        return {}
    if isinstance(val, dict):
        return {str(k): str(v) for k, v in val.items()}
    return {}


def _eval_review(node: ast.AST | None) -> dict[str, str]:
    if node is None:
        return {}
    try:
        val = ast.literal_eval(node)
    except (SyntaxError, ValueError):
        return {}
    if isinstance(val, dict):
        return {str(k): str(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set, frozenset)):
        return {str(k): "" for k in val}
    return {}


def _fmt_arg(arg: ast.arg, default: ast.expr | None = None) -> str:
    piece = arg.arg
    if arg.annotation is not None:
        piece = f"{piece}: {ast.unparse(arg.annotation)}"
    if default is not None:
        sep = " = " if arg.annotation is not None else "="
        piece = f"{piece}{sep}{ast.unparse(default)}"
    return piece


def _format_signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        return f"class {node.name}"
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ""
    args = node.args
    parts: list[str] = []

    all_pos = list(args.posonlyargs) + list(args.args)
    n_defaults = len(args.defaults)
    first_default = len(all_pos) - n_defaults
    for idx, arg in enumerate(all_pos):
        if idx == len(args.posonlyargs) and args.posonlyargs:
            parts.append("/")
        default = args.defaults[idx - first_default] if idx >= first_default else None
        parts.append(_fmt_arg(arg, default))
    if args.posonlyargs and len(args.posonlyargs) == len(all_pos):
        parts.append("/")

    if args.vararg:
        v = f"*{args.vararg.arg}"
        if args.vararg.annotation is not None:
            v = f"{v}: {ast.unparse(args.vararg.annotation)}"
        parts.append(v)
    elif args.kwonlyargs:
        parts.append("*")

    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(_fmt_arg(arg, default))

    if args.kwarg:
        k = f"**{args.kwarg.arg}"
        if args.kwarg.annotation is not None:
            k = f"{k}: {ast.unparse(args.kwarg.annotation)}"
        parts.append(k)

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({', '.join(parts)}){ret}"


def _page_key(rel_file: str) -> str:
    """Map `python/gdsfactory/...` to a logical API doc page stem."""
    rel = Path(rel_file).relative_to("python/gdsfactory")
    if len(rel.parts) == 1:
        if rel.name in _CORE_FILES:
            return "core"
        return rel.stem
    return rel.parts[0]


class _ApiItem(TypedDict):
    page: str
    path: str
    name: str
    kind: str
    file: str
    line: int
    signature: str
    description: str
    example: str | None
    alternative: dict[str, str]
    pending: list[str]
    removed: dict[str, str]
    review: dict[str, str]
    type_divergence: dict[str, str]
    adds: list[str]


def collect_api_items(root: Path = ROOT) -> list[_ApiItem]:
    """Collect every `@mirrors(...)` callable with its docstring and example."""
    pkg_dir = root / "python/gdsfactory"
    if not pkg_dir.is_dir():
        return []

    items: list[_ApiItem] = []
    for path in sorted(pkg_dir.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        rel = path.relative_to(root).as_posix()
        page = _page_key(rel)
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            for dec in node.decorator_list:
                if not (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Name)
                    and dec.func.id == "mirrors"
                    and dec.args
                ):
                    continue
                try:
                    up_path = ast.literal_eval(dec.args[0])
                except (SyntaxError, ValueError):
                    continue
                if not isinstance(up_path, str):
                    continue
                kws = {kw.arg: kw.value for kw in dec.keywords if kw.arg}
                raw_doc = ast.get_docstring(node, clean=False)
                desc, example = extract_docstring_example(raw_doc)
                items.append(
                    {
                        "page": page,
                        "path": up_path,
                        "name": node.name,
                        "kind": "class"
                        if isinstance(node, ast.ClassDef)
                        else "function",
                        "file": rel,
                        "line": dec.lineno,
                        "signature": _format_signature(node),
                        "description": desc,
                        "example": example,
                        "alternative": _eval_dict(kws.get("alternative")),
                        "pending": _eval_seq(kws.get("pending")),
                        "removed": _eval_dict(kws.get("removed")),
                        "review": _eval_review(kws.get("review")),
                        "type_divergence": _eval_dict(kws.get("type_divergence")),
                        "adds": _eval_seq(kws.get("adds")),
                    }
                )
    items.sort(key=lambda it: (it["page"], it["path"], it["file"], it["line"]))
    return items


def _render_page(page_key: str, items: list[_ApiItem]) -> str:
    title = PAGE_TITLES.get(page_key, page_key)
    with_ex = sum(1 for it in items if it["example"])
    lines = [
        f"# {title}",
        "",
        "*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*",
        "",
        f"{len(items)} mirrored callable(s) · {with_ex} with runnable examples.",
        "",
    ]

    if page_key == "routing":
        lines.extend(
            [
                "For new routes, [plan port pairs](../guide/routing.md) with `gf.plan` and call",
                "`mat(c, spines)`. See the [planner reference](../guide/routing-planners.md)",
                "and [materializer passes](../guide/routing-materializers.md).",
                "",
                "The supported compatibility functions below combine planning and placement",
                "or provide low-level helpers. See [one-call examples](../guide/routing-legacy.md).",
                "",
            ]
        )

    for it in items:
        lines.append(f"## `{it['path']}`")
        lines.append("")
        lines.append(f"```python\n{it['signature']}\n```")
        lines.append("")
        lines.append(
            f"*Source: [`{it['file']}:{it['line']}`](https://github.com/gdsfactory/gdsfactory/blob/main/{it['file']}#L{it['line']})*"
        )
        lines.append("")
        if it["description"]:
            lines.append(it["description"])
            lines.append("")

        notes: list[str] = []
        if it["alternative"]:
            pairs = ", ".join(
                f"`{k}` → `{v}`" for k, v in sorted(it["alternative"].items())
            )
            notes.append(f"- **Alternative:** {pairs}")
        if it["removed"]:
            pairs = "; ".join(f"`{k}` ({v})" for k, v in sorted(it["removed"].items()))
            notes.append(f"- **Removed:** {pairs}")
        if it["pending"]:
            names = ", ".join(f"`{k}`" for k in sorted(it["pending"]))
            notes.append(f"- **Pending:** {names}")
        if it["review"]:
            items_str = "; ".join(
                f"`{k}` ({v})" if v else f"`{k}`"
                for k, v in sorted(it["review"].items())
            )
            notes.append(f"- **Under review:** {items_str}")
        if it["type_divergence"]:
            pairs = "; ".join(
                f"`{k}` ({v})" for k, v in sorted(it["type_divergence"].items())
            )
            notes.append(f"- **Type divergence (review):** {pairs}")
        if it["adds"]:
            names = ", ".join(f"`{k}`" for k in sorted(it["adds"]))
            notes.append(f"- **gdsfactory10 additions:** {names}")
        if notes:
            lines.append('!!! note "Argument dispositions"')
            for note in notes:
                lines.append(f"    {note}")
            lines.append("")

        if it["example"]:
            lines.append("```gdsf")
            lines.append(it["example"])
            lines.append("```")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _render_index(by_page: dict[str, list[_ApiItem]]) -> str:
    total = sum(len(v) for v in by_page.values())
    with_ex = sum(1 for v in by_page.values() for it in v if it["example"])
    lines = [
        "# API reference",
        "",
        "*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*",
        "",
        f"**{total} mirrored callables** across {len(by_page)} modules — **{with_ex} / {total}** with runnable browser examples.",
        "",
    ]

    grouped_keys = {key for _, keys in API_GROUPS for key in keys}
    groups: list[tuple[str, list[str]]] = list(API_GROUPS)
    remaining = sorted(key for key in by_page if key not in grouped_keys)
    if remaining:
        groups.append(("Other modules", remaining))

    for group_title, keys in groups:
        present = [key for key in keys if key in by_page]
        if not present:
            continue
        lines.append(f"## {group_title}")
        lines.append("")
        if "routing" in present:
            lines.extend(
                [
                    "Start with [one connection](../guide/routing.md). For the gdsfactory10 API, see",
                    "[`gf.plan`](../guide/routing-planners.md) and [`@gf.materializer`](../guide/routing-materializers.md).",
                    "The table below covers the gdsfactory9 compatibility API.",
                    "",
                ]
            )
        lines.append("| Module | Callables | With examples |")
        lines.append("| --- | ---: | ---: |")
        for page_key in present:
            items = by_page[page_key]
            ex_count = sum(1 for it in items if it["example"])
            title = PAGE_TITLES.get(page_key, page_key)
            lines.append(f"| [{title}]({page_key}.md) | {len(items)} | {ex_count} |")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate(
    *,
    root: Path = ROOT,
    out_dir: Path | None = None,
    check: bool = False,
) -> tuple[list[str], list[_ApiItem]]:
    """Generate `docs/api/*.md`. Returns `(changed_relpaths, all_items)`."""
    api_dir = out_dir if out_dir is not None else root / "docs/api"
    items = collect_api_items(root)
    by_page: dict[str, list[_ApiItem]] = {}
    for it in items:
        by_page.setdefault(it["page"], []).append(it)

    expected: dict[str, str] = {"index.md": _render_index(by_page)}
    for page_key, page_items in sorted(by_page.items()):
        expected[f"{page_key}.md"] = _render_page(page_key, page_items)

    changed: list[str] = []
    if not check:
        api_dir.mkdir(parents=True, exist_ok=True)

    for filename, content in sorted(expected.items()):
        target = api_dir / filename
        rel = (
            target.relative_to(root).as_posix()
            if target.is_relative_to(root)
            else str(target)
        )
        if not target.exists() or target.read_text(encoding="utf-8") != content:
            changed.append(rel)
            if not check:
                target.write_text(content, encoding="utf-8")

    # Remove stale generated pages no longer backed by any @mirrors callable.
    if api_dir.is_dir():
        for existing in sorted(api_dir.glob("*.md")):
            if existing.name not in expected:
                rel = (
                    existing.relative_to(root).as_posix()
                    if existing.is_relative_to(root)
                    else str(existing)
                )
                changed.append(rel)
                if not check:
                    existing.unlink()

    return changed, items


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Exit 1 if docs/api/ is out of date."
    )
    parser.add_argument(
        "--missing",
        action="store_true",
        help="List all @mirrors callables missing an Example: section.",
    )
    args = parser.parse_args(argv)

    if args.missing:
        items = collect_api_items(ROOT)
        missing = [it for it in items if not it["example"]]
        with_ex = len(items) - len(missing)
        print(f"Examples coverage: {with_ex}/{len(items)} ({len(missing)} missing)")
        by_file: dict[str, list[str]] = {}
        for it in missing:
            by_file.setdefault(it["file"], []).append(it["name"])
        for file_rel, names in sorted(by_file.items()):
            print(f"  {file_rel} ({len(names)}): {', '.join(names)}")
        return 0

    changed, items = generate(check=args.check)
    with_ex = sum(1 for it in items if it["example"])
    if args.check:
        if changed:
            print(
                f"gen_api_docs: {len(changed)} file(s) out of date: {', '.join(changed)}",
                file=sys.stderr,
            )
            return 1
        print(f"gen_api_docs: ok ({len(items)} callables, {with_ex} with examples)")
        return 0

    print(
        f"gen_api_docs: {len(items)} callables ({with_ex} with examples), {len(changed)} file(s) updated"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
