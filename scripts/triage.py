#!/usr/bin/env python3
"""Parity triage: full-library GDS + netlist check, linked to `divergences.toml`, with interactive UI.

Two modes:

    python scripts/triage.py scan [--no-live] [--out target/triage.json] [--json]
    python scripts/triage.py serve [port] [--port 8787] [--no-live] [--no-open]

`scan` enumerates every cell in `gf.components` and gathers findings from:
- live Rust GDS reference diffs against `vendor/gdsfactory-test-data/gds/` (on by default)
- live netlist structure diffs against `tests/test-data-regression/` (on by default)
- `divergences.toml` (accepted per-cell divergences)
- `docs/migration/divergences/*.md` (model divergence pages)
- `tests/components/test_components.py` and `test_netlists.py` (`skip_test` sets)
- `ported/tests/LEDGER.md` (red tests in the latest ported suite run)
- `target/parity.log` (optional Hypothesis sweep log from `just parity`)
- `mirror.toml` (`review` and `pending` API surface items)

`serve` runs a local web app on `127.0.0.1` that shows every cell across all
checks, renders on-demand gdsfactory10 / reference / XOR visual diffs via
`gf.plot` alongside netlist diffs against recorded reference netlists, and lets
you accept, update, or remove entries in `divergences.toml` (regenerating the
ported tests and `cells.md` via `scripts/divergences.py`) or scaffold a new
model divergence page.

Run as `just triage` or `just triage-scan`.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import http.server
import io
import json
import multiprocessing
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
import time
import tokenize
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import warnings
import webbrowser
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, Required, TypedDict

if TYPE_CHECKING:
    from gdsfactory._gdsf import Component, Port
    from gdsfactory.difftest import DiffResult
    from gdsfactory.get_netlist import _Netlist


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "upstream"))

import divergences as divmod
import gen_api_docs

DEFAULT_OUT = ROOT / "target/triage.json"
CACHE_DIR = ROOT / "target/triage/cache"
UI_HTML = Path(__file__).resolve().parent / "triage_ui.html"
REF_GDS_DIR = ROOT / "vendor/gdsfactory-test-data/gds"
REF_NETLIST_DIR = ROOT / "tests/test-data-regression"
MAX_NETS_DISPLAY = 200

UPSTREAM_GF9_REPO = "https://github.com/gdsfactory/gdsfactory"
UPSTREAM_GF9_TAG = "v9.51.0"
UPSTREAM_GF9_BLOB = f"{UPSTREAM_GF9_REPO}/blob/{UPSTREAM_GF9_TAG}"
UPSTREAM_GF9_TARBALL = (
    f"{UPSTREAM_GF9_REPO}/archive/refs/tags/{UPSTREAM_GF9_TAG}.tar.gz"
)
_UPSTREAM_GF9_LOCK = threading.Lock()
_UPSTREAM_GF9_RESOLVERS: dict[Path, "_UpstreamSourceResolver"] = {}

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")
SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
CHECK_ORDER = ("gds", "netlist", "parity")


class _ParityLog(TypedDict):
    exists: bool
    seed: str | None
    divergences: dict[str, str]
    slivers: set[str]
    advisory: dict[str, str]


class _ModelPage(TypedDict):
    slug: str
    title: str
    path: str
    cells: list[str]


class _UpstreamSource(TypedDict):
    tag: str
    file: str
    line: int
    url: str
    params: list[str]
    has_var_kw: bool
    signature: str
    doc: str


class _Mirror(TypedDict):
    id: str
    path: str
    name: str
    kind: str
    file: str
    line: int
    end_line: int
    params: list[str]
    signature: str
    doc: str
    example: str | None
    upstream: _UpstreamSource | None
    alternative: dict[str, str]
    pending: list[str]
    removed: dict[str, str]
    review: dict[str, str]
    type_divergence: dict[str, str]
    adds: list[str]
    bucket: str


type _Argument = (
    str | int | float | bool | None | dict[str, _Argument] | list[_Argument]
)
type _Resolved[T] = (
    T | str | int | float | bool | None | dict[str, _Resolved[T]] | list[_Resolved[T]]
)


class _Example(TypedDict):
    ok: bool
    stdout: str
    result: str | None
    images: list[str]
    error: str | None
    elapsed_s: float


class _Nets(TypedDict):
    ours: list[dict[str, str]]
    ref: list[dict[str, str]]
    ours_total: int
    ref_total: int
    truncated: bool


class _Comparison(TypedDict, total=False):
    status: Required[str]
    reason: str
    xor_area: float
    has_ref: bool
    ref_path: str | None
    instances_match: bool
    ports_match: bool
    nets_match: bool
    summary: dict[str, int]
    instances: list[dict[str, int | str]]
    ports: dict[str, list[str]]
    nets: _Nets


class _Label(TypedDict):
    text: str
    layer: str
    x: float
    y: float
    count: int
    present_in: str


class _LabelDiff(TypedDict):
    differs: bool
    ref_total: int
    ours_total: int
    common_total: int
    only_ref_total: int
    only_ours_total: int
    layers: list[str]
    items: list[_Label]
    truncated: bool


class _ReferencePort(TypedDict, total=False):
    name: Required[str]
    center: Sequence[float]
    x: float
    y: float
    width: float
    orientation: float


class _Fallback(TypedDict, total=False):
    status: str
    reason: str
    gds: str
    gds_error: str
    netlist: _Netlist
    netlist_error: str
    ports: list[_ReferencePort]


class _ParityRun(TypedDict, total=False):
    cell: str
    status: str
    reason: str
    examples: int
    seed: int
    elapsed_s: float
    repro: str
    output: str


class _Check(TypedDict):
    status: str
    reason: str
    accepted: NotRequired[bool]


class _Cell(TypedDict):
    name: str
    bucket: str
    divergence: dict[str, object] | None
    checks: dict[str, _Check]
    has_ref_gds: bool
    has_ref_netlist: bool
    test_skipped: dict[str, bool]
    parity_run: _ParityRun | None
    upstream_available: bool
    repro: dict[str, str]


class _Report(TypedDict):
    generated_at: str
    summary: dict[str, int]
    sources: dict[str, str | int | Mapping[str, object] | None]
    kinds: dict[str, str]
    check_names: list[str]
    model_pages: list[_ModelPage]
    cells: list[_Cell]
    other_failures: list[dict[str, str]]
    api_review: list[dict[str, str]]
    mirrors: list[_Mirror]


class _Port(TypedDict):
    x: float
    y: float
    width: float
    orientation: float


class _PortDiff(TypedDict):
    name: str
    status: str
    ours: _Port | None
    theirs: _Port | None
    delta: NotRequired[dict[str, float]]


class _Inspection(TypedDict, total=False):
    upstream_available: bool
    cell: str
    source: str
    ref_label: str
    available_sources: list[str]
    error: str
    has_differences: bool
    metrics: dict[str, float]
    layers: list[dict[str, str | float]]
    labels: _LabelDiff | None
    ports: list[_PortDiff] | None
    netlist: _Comparison | None
    images: dict[str, str | None]
    cached: bool


class _Job(TypedDict):
    name: str
    ours_gds: str
    ref_gds: str | None
    ref_label: str
    source: str
    available_sources: list[str]
    netlist: _Comparison | None
    ports: list[_PortDiff] | None
    img_dir: str
    cell_json: str
    no_ref_reason: NotRequired[str | None]


def _mkdir_p(path: Path) -> None:
    """`mkdir -p`, repairing any dangling symlink ancestor (e.g. `target` after `mbx gc`)."""
    for candidate in (path, *path.parents):
        if candidate.is_symlink() and not candidate.exists():
            candidate.resolve().mkdir(parents=True, exist_ok=True)
    path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Source readers
# ---------------------------------------------------------------------------


def parse_ledger_failures(
    ledger_path: Path,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Parse the latest run metadata and red rows from `ported/tests/LEDGER.md`."""
    if not ledger_path.exists():
        return {}, []
    text = ledger_path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    run_match = re.search(
        r"^\| (\d{4}-\d\d-\d\d) \| `([^`]+)` \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+)",
        text,
        re.MULTILINE,
    )
    if run_match:
        date, commit, passed, failed, errors, import_errors, skipped = (
            run_match.groups()
        )
        meta = {
            "date": date,
            "commit": commit,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "import_errors": import_errors,
            "skipped": skipped,
        }

    failures: list[dict[str, str]] = []
    in_table = False
    for line in text.splitlines():
        if line.strip() == "| Test | Status | Disposition | Reason |":
            in_table = True
            continue
        if in_table:
            if line.startswith("| ---"):
                continue
            if not line.startswith("|"):
                in_table = False
                continue
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cols) >= 4:
                failures.append(
                    {
                        "test": cols[0].strip("`"),
                        "status": cols[1],
                        "disposition": cols[2],
                        "reason": cols[3],
                    }
                )
    return meta, failures


def _extract_parity_dict(text: str) -> dict[str, str]:
    """Extract `{cell: detail}` from a pytest `assert not {...}` line."""
    match = re.search(r"assert not (\{.*\})", text)
    if not match:
        return {}
    raw = match.group(1)
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items()}
    except (SyntaxError, ValueError):
        pass
    # Truncated dict fallback: extract `'cell_name': '...'` pairs.
    out: dict[str, str] = {}
    for m in re.finditer(r"'([A-Za-z0-9_]+)'\s*:\s*(\"[^\"]*\"|'[^']*')", raw):
        out[m.group(1)] = m.group(2).strip("'\"")
    return out


def parse_parity_log_details(log_path: Path) -> _ParityLog:
    """Parse `target/parity.log` for seed, divergences, slivers, and advisory rejections."""
    if not log_path.exists():
        return {
            "exists": False,
            "seed": None,
            "divergences": {},
            "slivers": set(),
            "advisory": {},
        }
    text = log_path.read_text(encoding="utf-8", errors="replace")
    seed_match = re.search(r"parity seed:\s*(\S+)", text) or re.search(
        r"--hypothesis-seed=(\S+)", text
    )
    seed = seed_match.group(1) if seed_match else None
    found: dict[str, str] = {}
    slivers: set[str] = set()
    advisory: dict[str, str] = {}

    in_div_block = False
    for line in text.splitlines():
        if "parity divergences:" in line:
            in_div_block = True
            continue
        if in_div_block:
            m_div = re.match(r"^\s*(?:E\s+)?([A-Za-z0-9_]+):\s*(.+)$", line)
            if m_div and not line.lstrip().startswith(("E   assert ", "assert ")):
                found[m_div.group(1)] = m_div.group(2).strip()
                continue
            in_div_block = False
        if "assert not {" in line:
            for k, v in _extract_parity_dict(line).items():
                found.setdefault(k, v)
        m_sliv = re.search(
            r"sliver-scale geometry divergence \(tolerated\) in \d+ cell\(s\):\s*(.+)$",
            line,
        )
        if m_sliv:
            for item in m_sliv.group(1).split(","):
                name = item.strip()
                if SAFE_NAME_RE.match(name):
                    slivers.add(name)
        m_adv = re.search(
            r"UserWarning:\s*([A-Za-z0-9_]+):\s*(both-reject|upstream-reject)\s*\(tolerated\)",
            line,
        )
        if m_adv:
            advisory[m_adv.group(1)] = m_adv.group(2)

    return {
        "exists": True,
        "seed": seed,
        "divergences": found,
        "slivers": slivers,
        "advisory": advisory,
    }


def parse_parity_log(log_path: Path) -> tuple[str | None, dict[str, str]]:
    """Parse `target/parity.log` (seed and divergent `{cell: detail}` map)."""
    details = parse_parity_log_details(log_path)
    return details["seed"], details["divergences"]


def load_model_pages(
    docs_dir: Path, cells: Mapping[str, Mapping[str, object]]
) -> list[_ModelPage]:
    """All authored divergence pages under `docs/migration/divergences/`."""
    if not docs_dir.is_dir():
        return []
    cell_page_owners: dict[str, list[str]] = {}
    for cell_name, entry in cells.items():
        slug = entry.get("page")
        if isinstance(slug, str) and slug:
            cell_page_owners.setdefault(slug, []).append(cell_name)
    pages: list[_ModelPage] = []
    for path in sorted(docs_dir.glob("*.md")):
        if path.name in {"index.md", "cells.md"}:
            continue
        slug = path.stem
        first = path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        pages.append(
            {
                "slug": slug,
                "title": first,
                "path": f"docs/migration/divergences/{path.name}",
                "cells": sorted(cell_page_owners.get(slug, [])),
            }
        )
    return pages


def load_api_review(mirror_path: Path) -> list[dict[str, str]]:
    """All `review` and `pending` entries from `mirror.toml`."""
    if not mirror_path.exists():
        return []
    data = tomllib.loads(mirror_path.read_text(encoding="utf-8"))
    items = []
    for fqname, entry in sorted(data.get("names", {}).items()):
        status = entry.get("status")
        if status in {"review", "pending"}:
            items.append(
                {
                    "name": fqname,
                    "kind": str(entry.get("kind", "-")),
                    "status": str(status),
                    "note": str(entry.get("note", "")),
                }
            )
    return items


def _eval_mirrors_seq(node: ast.AST | None) -> list[str]:
    if node is None:
        return []
    try:
        val = ast.literal_eval(node)
    except (SyntaxError, ValueError):
        return []
    if isinstance(val, (list, tuple, set, frozenset)):
        return [str(x) for x in val]
    return []


def _eval_mirrors_dict(node: ast.AST | None) -> dict[str, str]:
    if node is None:
        return {}
    try:
        val = ast.literal_eval(node)
    except (SyntaxError, ValueError):
        return {}
    if isinstance(val, dict):
        return {str(k): str(v) for k, v in val.items()}
    return {}


def _eval_mirrors_review(node: ast.AST | None) -> dict[str, str]:
    """Parse `review=(...)` or `review={arg: "recommendation: reason"}` into a dict."""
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


def _node_params(node: ast.AST) -> list[str]:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return []
    args = node.args
    names = [a.arg for a in args.posonlyargs] + [a.arg for a in args.args]
    if args.vararg:
        names.append(f"*{args.vararg.arg}")
    names += [a.arg for a in args.kwonlyargs]
    if args.kwarg:
        names.append(f"**{args.kwarg.arg}")
    return [n for n in names if n not in {"self", "cls"}]


def _extract_signature(source_lines: list[str], node: ast.AST) -> str:
    """Extract the exact Python signature header for a def/class/alias AST node."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        end_ln = node.end_lineno or node.lineno
        code = "".join(source_lines[node.lineno - 1 : end_ln])
        depth = 0
        end_pos: tuple[int, int] | None = None
        try:
            for tok in tokenize.generate_tokens(io.StringIO(code).readline):
                if tok.type == tokenize.OP:
                    if tok.string in "([{":
                        depth += 1
                    elif tok.string in ")]}":
                        depth -= 1
                    elif tok.string == ":" and depth == 0:
                        end_pos = tok.start
                        break
        except tokenize.TokenError:
            pass
        if end_pos is not None:
            lines = code.splitlines()
            r, c = end_pos
            sig_lines = lines[: r - 1] + [lines[r - 1][:c]]
            sig = textwrap.dedent("\n".join(sig_lines)).rstrip()
            if sig:
                return sig
        if isinstance(node, ast.ClassDef):
            return f"class {node.name}"
        return f"def {node.name}({', '.join(_node_params(node))})"
    if isinstance(node, ast.Assign):
        end_ln = node.end_lineno or node.lineno
        return textwrap.dedent("".join(source_lines[node.lineno - 1 : end_ln])).strip()
    return ""


def ensure_upstream_gf9_source(
    root: Path = ROOT,
    *,
    allow_download: bool | None = None,
    timeout_s: float = 30.0,
) -> Path | None:
    """Return a local cached copy of gdsfactory9 (`v9.51.0`) `.py` sources."""
    cache_dir = root / "target/triage" / f"upstream-{UPSTREAM_GF9_TAG}"
    pkg_dir = cache_dir / "gdsfactory"
    sentinel = cache_dir / ".ready"
    is_repo_root = root.resolve() == ROOT.resolve()
    if pkg_dir.is_dir() and (sentinel.is_file() or not is_repo_root):
        return cache_dir

    if allow_download is None:
        allow_download = (
            is_repo_root
            and not os.environ.get("PYTEST_CURRENT_TEST")
            and os.environ.get("GDSF_TRIAGE_OFFLINE") != "1"
        )
    if not allow_download:
        return None

    with _UPSTREAM_GF9_LOCK:
        if pkg_dir.is_dir() and sentinel.is_file():
            return cache_dir
        try:
            _mkdir_p(cache_dir.parent)
            with urllib.request.urlopen(
                UPSTREAM_GF9_TARBALL, timeout=timeout_s
            ) as resp:
                data = resp.read()
            tmp_dir = Path(
                tempfile.mkdtemp(
                    prefix=f"upstream-{UPSTREAM_GF9_TAG}-", dir=cache_dir.parent
                )
            )
            try:
                with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                    for member in tf.getmembers():
                        if not member.isfile() or not member.name.endswith(".py"):
                            continue
                        parts = Path(member.name).parts
                        if len(parts) < 3 or parts[1] != "gdsfactory":
                            continue
                        if ".." in parts or "klayout" in parts:
                            continue
                        extracted = tf.extractfile(member)
                        if extracted is None:
                            continue
                        dest = tmp_dir.joinpath(*parts[1:])
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(extracted.read())
                (tmp_dir / ".ready").write_text(
                    f"{UPSTREAM_GF9_TAG}\n", encoding="utf-8"
                )
                if cache_dir.exists():
                    shutil.rmtree(cache_dir)
                tmp_dir.rename(cache_dir)
            except BaseException:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise
            return cache_dir
        except (OSError, urllib.error.URLError, tarfile.TarError) as err:
            print(
                f"warning: could not fetch gdsfactory9 {UPSTREAM_GF9_TAG}: {err}",
                file=sys.stderr,
            )
            return None


def _is_overload(node: ast.AST) -> bool:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


class _UpstreamSourceResolver:
    """AST-based resolver for `gdsfactory.<...>.<symbol>` in a cached gdsfactory9 tree."""

    def __init__(self, src_root: Path) -> None:
        self.src_root = src_root
        self._parsed: dict[Path, tuple[ast.Module | None, list[str]]] = {}
        self._resolved: dict[str, _UpstreamSource | None] = {}

    def _parse(self, path: Path) -> tuple[ast.Module | None, list[str]]:
        if path not in self._parsed:
            try:
                text = path.read_text(encoding="utf-8")
                self._parsed[path] = (ast.parse(text), text.splitlines(keepends=True))
            except (OSError, SyntaxError):
                self._parsed[path] = (None, [])
        return self._parsed[path]

    def _find(
        self, mod_parts: list[str], attr: str, depth: int = 0
    ) -> tuple[Path, ast.AST, list[str]] | None:
        if depth > 6 or not mod_parts:
            return None
        base = self.src_root.joinpath(*mod_parts)
        candidates = [base.with_suffix(".py"), base / "__init__.py"]

        for f in candidates:
            if not f.is_file():
                continue
            tree, lines = self._parse(f)
            if tree is None:
                continue
            defs = [
                node
                for node in tree.body
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                )
                and node.name == attr
            ]
            if defs:
                non_overloads = [n for n in defs if not _is_overload(n)]
                chosen = non_overloads[-1] if non_overloads else defs[-1]
                return (f, chosen, lines)
            for node in tree.body:
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        bound = alias.asname or alias.name
                        if bound != attr:
                            continue
                        orig = alias.name
                        if node.level > 0:
                            is_pkg = f.name == "__init__.py"
                            pkg_parts = (
                                list(mod_parts) if is_pkg else list(mod_parts[:-1])
                            )
                            up = node.level - 1
                            target_mod = (
                                pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
                            )
                            if node.module:
                                target_mod += node.module.split(".")
                        else:
                            target_mod = (node.module or "").split(".")
                        if target_mod and target_mod[0] == "gdsfactory":
                            res = self._find(target_mod, orig, depth + 1)
                            if res is not None:
                                return res

        sub_py = base / f"{attr}.py"
        if sub_py.is_file():
            res = self._find([*mod_parts, attr], attr, depth + 1)
            if res is not None:
                return res

        if len(mod_parts) >= 2:
            cls_res = self._find(mod_parts[:-1], mod_parts[-1], depth + 1)
            if cls_res is not None and isinstance(cls_res[1], ast.ClassDef):
                f, _, lines = cls_res
                cls_node = cls_res[1]
                methods = [
                    item
                    for item in cls_node.body
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and item.name == attr
                ]
                if methods:
                    non_overloads = [n for n in methods if not _is_overload(n)]
                    chosen = non_overloads[-1] if non_overloads else methods[-1]
                    return (f, chosen, lines)

        for f in candidates:
            if not f.is_file():
                continue
            tree, lines = self._parse(f)
            if tree is None:
                continue
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == attr:
                            if isinstance(node.value, ast.Name):
                                res = self._find(mod_parts, node.value.id, depth + 1)
                                if res is not None:
                                    return res
                            if (
                                isinstance(node.value, ast.Call)
                                and isinstance(node.value.func, ast.Name)
                                and node.value.func.id == "partial"
                                and node.value.args
                                and isinstance(node.value.args[0], ast.Name)
                            ):
                                res = self._find(
                                    mod_parts, node.value.args[0].id, depth + 1
                                )
                                if res is not None:
                                    return res
                            return (f, node, lines)
        return None

    def resolve(self, up_path: str) -> _UpstreamSource | None:
        if up_path in self._resolved:
            return self._resolved[up_path]
        parts = up_path.split(".")
        res: tuple[Path, ast.AST, list[str]] | None = None
        if len(parts) >= 2 and parts[0] == "gdsfactory":
            res = self._find(parts[:-1], parts[-1])
            if res is None and len(parts) > 2:
                res = self._find(["gdsfactory"], parts[-1])
        if res is None:
            self._resolved[up_path] = None
            return None
        f, node, lines = res
        rel_file = f.relative_to(self.src_root).as_posix()
        lineno = getattr(node, "lineno", 1)
        sig = _extract_signature(lines, node)
        doc = (
            ast.get_docstring(node, clean=True) or ""
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            else ""
        )
        info: _UpstreamSource = {
            "tag": UPSTREAM_GF9_TAG,
            "file": rel_file,
            "line": lineno,
            "url": f"{UPSTREAM_GF9_BLOB}/{rel_file}#L{lineno}",
            "params": _node_params(node),
            "has_var_kw": isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.args.kwarg is not None,
            "signature": sig,
            "doc": doc,
        }
        self._resolved[up_path] = info
        return info


def _get_upstream_gf9_resolver(
    root: Path = ROOT,
    *,
    upstream_src: Path | None = None,
) -> _UpstreamSourceResolver | None:
    src_root = (
        upstream_src if upstream_src is not None else ensure_upstream_gf9_source(root)
    )
    if src_root is None or not (src_root / "gdsfactory").is_dir():
        return None
    key = src_root.resolve()
    resolver = _UPSTREAM_GF9_RESOLVERS.get(key)
    if resolver is None:
        resolver = _UpstreamSourceResolver(key)
        _UPSTREAM_GF9_RESOLVERS[key] = resolver
    return resolver


def scan_mirrors(
    root: Path = ROOT,
    *,
    upstream_src: Path | None = None,
) -> list[_Mirror]:
    """AST-scan every `@mirrors(...)` decorator under `python/gdsfactory/`."""
    pkg_dir = root / "python/gdsfactory"
    if not pkg_dir.is_dir():
        return []

    up_resolver = _get_upstream_gf9_resolver(root, upstream_src=upstream_src)

    found: list[_Mirror] = []
    for path in sorted(pkg_dir.rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
        except (OSError, SyntaxError):
            continue
        source_lines = text.splitlines(keepends=True)
        rel = path.relative_to(root).as_posix()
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
                ):
                    continue
                if not dec.args:
                    continue
                try:
                    up_path = ast.literal_eval(dec.args[0])
                except (SyntaxError, ValueError):
                    continue
                if not isinstance(up_path, str):
                    continue
                kws = {kw.arg: kw.value for kw in dec.keywords if kw.arg}
                alternative = _eval_mirrors_dict(kws.get("alternative"))
                pending = _eval_mirrors_seq(kws.get("pending"))
                removed = _eval_mirrors_dict(kws.get("removed"))
                review = _eval_mirrors_review(kws.get("review"))
                type_divergence = _eval_mirrors_dict(kws.get("type_divergence"))
                adds = _eval_mirrors_seq(kws.get("adds"))

                if review:
                    bucket = "review"
                elif type_divergence:
                    bucket = "type_divergence"
                elif pending:
                    bucket = "pending"
                elif removed or alternative:
                    bucket = "diverged"
                else:
                    bucket = "clean"

                raw_doc = ast.get_docstring(node, clean=False)
                doc_desc, doc_example = gen_api_docs.extract_docstring_example(raw_doc)
                up_info = (
                    up_resolver.resolve(up_path) if up_resolver is not None else None
                )
                found.append(
                    {
                        "id": f"{rel}:{node.name}:{dec.lineno}",
                        "path": up_path,
                        "name": node.name,
                        "kind": "class"
                        if isinstance(node, ast.ClassDef)
                        else "function",
                        "file": rel,
                        "line": dec.lineno,
                        "end_line": dec.end_lineno or dec.lineno,
                        "params": _node_params(node),
                        "signature": _extract_signature(source_lines, node),
                        "doc": doc_desc,
                        "example": doc_example,
                        "upstream": up_info,
                        "alternative": alternative,
                        "pending": pending,
                        "removed": removed,
                        "review": review,
                        "type_divergence": type_divergence,
                        "adds": adds,
                        "bucket": bucket,
                    }
                )

    rank = {"review": 0, "type_divergence": 1, "pending": 2, "diverged": 3, "clean": 4}
    found.sort(
        key=lambda item: (
            rank[item["bucket"]],
            item["path"],
            item["file"],
            item["line"],
        )
    )
    return found


def _format_mirrors_decorator(
    indent: str,
    up_path: str,
    *,
    alternative: dict[str, str],
    pending: list[str],
    removed: dict[str, str],
    review: dict[str, str] | list[str],
    type_divergence: dict[str, str] | None = None,
    adds: list[str],
) -> str:
    """Format a canonical `@mirrors(...)` decorator preserving `indent`."""
    inner = indent + "    "
    inner2 = indent + "        "
    parts: list[str] = []

    def fmt_dict(name: str, mapping: dict[str, str]) -> str:
        items = sorted(mapping.items())
        if len(items) == 1:
            k, v = items[0]
            one = f"{inner}{name}={{{json.dumps(k)}: {json.dumps(v)}}},"
            if len(one) <= 96:
                return one
        body = "\n".join(f"{inner2}{json.dumps(k)}: {json.dumps(v)}," for k, v in items)
        return f"{inner}{name}={{\n{body}\n{inner}}},"

    def fmt_tuple(name: str, seq: list[str]) -> str:
        items = sorted(dict.fromkeys(seq))
        if len(items) == 1:
            return f"{inner}{name}=({json.dumps(items[0])},),"
        inline = f"{inner}{name}=(" + ", ".join(json.dumps(x) for x in items) + "),"
        if len(inline) <= 96:
            return inline
        body = "\n".join(f"{inner2}{json.dumps(x)}," for x in items)
        return f"{inner}{name}=(\n{body}\n{inner}),"

    if alternative:
        parts.append(fmt_dict("alternative", alternative))
    if pending:
        parts.append(fmt_tuple("pending", pending))
    if removed:
        parts.append(fmt_dict("removed", removed))
    if review:
        if isinstance(review, dict) and any(v.strip() for v in review.values()):
            parts.append(fmt_dict("review", review))
        else:
            parts.append(fmt_tuple("review", list(review)))
    if type_divergence:
        parts.append(fmt_dict("type_divergence", type_divergence))
    if adds:
        parts.append(fmt_tuple("adds", adds))

    if not parts:
        return f"{indent}@mirrors({json.dumps(up_path)})"
    return (
        f"{indent}@mirrors(\n{inner}{json.dumps(up_path)},\n"
        + "\n".join(parts)
        + f"\n{indent})"
    )


def update_mirrors_decorator(
    payload: Mapping[str, object],
    *,
    root: Path = ROOT,
) -> list[str]:
    """Rewrite a single `@mirrors(...)` decorator in `python/gdsfactory/`."""
    file_rel = str(payload.get("file", "")).strip()
    func_name = str(payload.get("name", "")).strip()
    up_path = str(payload.get("path", "")).strip()
    if not file_rel or not func_name or not up_path:
        raise ValueError("file, name, and path are required")

    # Select a package source file by its repository-relative name. The client
    # identifies a scanned decorator, not an arbitrary filesystem path.
    pkg_dir = root / "python/gdsfactory"
    target = next(
        (
            p.resolve()
            for p in pkg_dir.rglob("*.py")
            if p.relative_to(root).as_posix() == file_rel
        ),
        None,
    )
    if (
        target is None
        or not target.is_relative_to(pkg_dir.resolve())
        or not target.is_file()
    ):
        raise ValueError(f"invalid target file: {file_rel!r}")

    def clean_dict(val: object, label: str) -> dict[str, str]:
        if val is None:
            return {}
        if not isinstance(val, dict):
            raise ValueError(f"{label} must be an object")
        out: dict[str, str] = {}
        for k, v in val.items():
            ks, vs = str(k).strip(), str(v).strip()
            if not ks:
                raise ValueError(f"{label} has an empty argument name")
            if not vs:
                raise ValueError(f"{label}[{ks!r}] requires a non-empty value/reason")
            out[ks] = vs
        return out

    def clean_list(val: object, label: str) -> list[str]:
        if val is None:
            return []
        if not isinstance(val, list):
            raise ValueError(f"{label} must be a list")
        out = []
        for x in val:
            xs = str(x).strip()
            if xs and xs not in out:
                out.append(xs)
        return out

    def clean_review(val: object) -> dict[str, str]:
        if val is None:
            return {}
        if isinstance(val, list):
            out: dict[str, str] = {}
            for x in val:
                xs = str(x).strip()
                if xs:
                    out.setdefault(xs, "")
            return out
        if isinstance(val, dict):
            out = {}
            for k, v in val.items():
                ks = str(k).strip()
                if not ks:
                    raise ValueError("review has an empty argument name")
                out[ks] = str(v).strip()
            return out
        raise ValueError("review must be a list or object")

    alternative = clean_dict(payload.get("alternative"), "alternative")
    pending = clean_list(payload.get("pending"), "pending")
    removed = clean_dict(payload.get("removed"), "removed")
    review = clean_review(payload.get("review"))
    type_divergence = clean_dict(payload.get("type_divergence"), "type_divergence")
    adds = clean_list(payload.get("adds"), "adds")

    src = target.read_text(encoding="utf-8")
    tree = ast.parse(src)
    match_node: ast.AST | None = None
    match_dec: ast.Call | None = None
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if node.name != func_name:
            continue
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Name)
                and dec.func.id == "mirrors"
                and dec.args
            ):
                try:
                    dp = ast.literal_eval(dec.args[0])
                except (SyntaxError, ValueError):
                    continue
                if dp == up_path:
                    match_node = node
                    match_dec = dec
                    break
        if match_dec is not None:
            break

    if match_node is None or match_dec is None or match_dec.end_lineno is None:
        raise ValueError(
            f"@mirrors({up_path!r}) on {func_name} not found in {file_rel}"
        )

    # Validate that each disposition makes sense for the local and gdsfactory9 signatures.
    seen: dict[str, str] = {}
    for kind, keys in (
        ("alternative", list(alternative.keys())),
        ("pending", pending),
        ("removed", list(removed.keys())),
        ("review", list(review.keys())),
        ("type_divergence", list(type_divergence.keys())),
        ("adds", adds),
    ):
        for arg in keys:
            if arg in seen:
                raise ValueError(
                    f"argument {arg!r} listed in both {seen[arg]!r} and {kind!r}"
                )
            seen[arg] = kind

    local_params = {p for p in _node_params(match_node) if not p.startswith("*")}
    kws = {kw.arg: kw.value for kw in match_dec.keywords if kw.arg}
    existing_adds = set(_eval_mirrors_seq(kws.get("adds")))
    up_resolver = _get_upstream_gf9_resolver(root)
    # Resolve the literal from the matched source, not the request's path.
    mirror_path = ast.literal_eval(match_dec.args[0])
    up_info = up_resolver.resolve(mirror_path) if up_resolver is not None else None
    up_params = (
        {p for p in up_info.get("params", []) if not p.startswith("*")}
        if up_info is not None
        else None
    )
    up_has_var_kw = bool(up_info.get("has_var_kw")) if up_info is not None else False

    for arg in adds:
        if arg not in local_params:
            raise ValueError(f"adds[{arg!r}] is not a parameter of {func_name}")
        if up_params is not None and arg in up_params and arg not in existing_adds:
            raise ValueError(
                f"adds[{arg!r}] already exists in gdsfactory9 {UPSTREAM_GF9_TAG}"
            )

    for arg in type_divergence:
        if arg != "return" and arg not in local_params:
            raise ValueError(
                f"type_divergence[{arg!r}] is not a parameter of {func_name}"
            )
        if (
            arg != "return"
            and up_params is not None
            and not up_has_var_kw
            and arg not in up_params
        ):
            raise ValueError(
                f"type_divergence[{arg!r}] is a gdsfactory10-only parameter (not in gdsfactory9 {UPSTREAM_GF9_TAG}); use 'adds'"
            )

    if up_params is not None and not up_has_var_kw:
        for kind, keys in (
            ("alternative", list(alternative.keys())),
            ("pending", pending),
            ("removed", list(removed.keys())),
            ("review", list(review.keys())),
        ):
            for arg in keys:
                if arg in local_params and arg not in up_params:
                    raise ValueError(
                        f"{kind}[{arg!r}] is a gdsfactory10-only parameter (not in gdsfactory9 {UPSTREAM_GF9_TAG}); use 'adds'"
                    )

    for arg, replacement in alternative.items():
        if local_params and replacement not in local_params:
            raise ValueError(
                f"alternative[{arg!r}] target {replacement!r} is not a parameter of {func_name}"
            )
        if replacement == arg:
            raise ValueError(
                f"alternative[{arg!r}] target cannot match the argument name"
            )

    lines = src.splitlines(keepends=True)
    start_idx = match_dec.lineno - 1
    end_idx = match_dec.end_lineno
    first_line = lines[start_idx]
    indent = first_line[: len(first_line) - len(first_line.lstrip(" \t"))]
    replacement = (
        _format_mirrors_decorator(
            indent,
            up_path,
            alternative=alternative,
            pending=pending,
            removed=removed,
            review=review,
            type_divergence=type_divergence,
            adds=adds,
        )
        + "\n"
    )

    new_src = "".join(lines[:start_idx]) + replacement + "".join(lines[end_idx:])
    # Verify valid Python syntax before writing.
    ast.parse(new_src)
    if new_src == src:
        return []
    target.write_text(new_src, encoding="utf-8")
    return [file_rel]


_UPSTREAM_LOCK = threading.Lock()


def upstream_available() -> bool:
    try:
        import upstream

        return bool(upstream.available())
    except Exception:
        return False


def ensure_upstream_venv(root: Path = ROOT, timeout_s: int = 600) -> tuple[bool, str]:
    """Ensure `upstream/.venv` is provisioned (`uv sync --project upstream`)."""
    upstream_venv = root / "upstream/.venv"
    if upstream_venv.is_dir():
        return True, ""
    with _UPSTREAM_LOCK:
        if upstream_venv.is_dir():
            return True, ""
        prep = subprocess.run(
            ["uv", "sync", "--project", "upstream"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = ((prep.stdout or "") + "\n" + (prep.stderr or "")).strip()
        return prep.returncode == 0, out[-8000:]


TRIAGE_ARGS_PATH = ROOT / "scripts/triage_args.toml"


def load_triage_args(path: Path = TRIAGE_ARGS_PATH) -> dict[str, dict[str, _Argument]]:
    """Default arguments for cells that take a required argument (`triage_args.toml`)."""
    if not path.exists():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def resolve_components[T](
    value: _Argument, get_component: Callable[[str], T]
) -> _Resolved[T]:
    """Replace every `{"__gdsf_component__": name}` in `value` with `get_component(name)`."""
    if isinstance(value, dict):
        if set(value) == {"__gdsf_component__"}:
            name = value["__gdsf_component__"]
            if not isinstance(name, str):
                raise ValueError("expected a component name")
            return get_component(name)
        return {k: resolve_components(v, get_component) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_components(v, get_component) for v in value]
    return value


def upstream_default_params(cell_name: str) -> dict[str, object]:
    """JSON-serializable default kwargs for `upstream/worker.py`, matching `build_cell`."""
    return dict(load_triage_args().get(cell_name, {}))


_RUN_EXAMPLE_HARNESS = r"""
import ast, base64, io, json, os, sys, traceback, types, contextlib

source = json.load(sys.stdin)["source"]
images = []

class _Image:
    def __init__(self, data=None, format="png", **kwargs):
        self.data = bytes(data) if data is not None else b""
        self.format = format

def _capture_obj(obj):
    if obj is None:
        return False
    if isinstance(obj, _Image) and obj.data:
        images.append(base64.b64encode(obj.data).decode("ascii"))
        return True
    repr_png = getattr(obj, "_repr_png_", None)
    if callable(repr_png):
        try:
            data = repr_png()
            if isinstance(data, (bytes, bytearray)) and data:
                images.append(base64.b64encode(bytes(data)).decode("ascii"))
                return True
        except Exception:
            pass
    plot = getattr(obj, "plot", None)
    if callable(plot):
        try:
            data = plot(show=False)
            if isinstance(data, (bytes, bytearray)) and data:
                images.append(base64.b64encode(bytes(data)).decode("ascii"))
                return True
        except Exception:
            pass
    return False

def _display(obj=None, *args, **kwargs):
    _capture_obj(obj)

ipython = types.ModuleType("IPython")
display_mod = types.ModuleType("IPython.display")
display_mod.Image = _Image
display_mod.display = _display
ipython.display = display_mod
sys.modules["IPython"] = ipython
sys.modules["IPython.display"] = display_mod

buf_out = io.StringIO()
result_text = None
error_text = None
ns = {"__name__": "__main__"}
script_path = os.path.join(os.getcwd(), "example.py")
with open(script_path, "w", encoding="utf-8") as fh:
    fh.write(source)

try:
    tree = ast.parse(source, script_path, "exec")
    body = tree.body
    with contextlib.redirect_stdout(buf_out):
        if body and isinstance(body[-1], ast.Expr):
            head, last = body[:-1], body[-1]
            if head:
                exec(compile(ast.Module(head, []), script_path, "exec"), ns)
            val = eval(compile(ast.Expression(last.value), script_path, "eval"), ns)
            if val is not None:
                is_img = _capture_obj(val)
                if not is_img:
                    result_text = repr(val)
        else:
            exec(compile(tree, script_path, "exec"), ns)
except BaseException:
    error_text = traceback.format_exc()

json.dump(
    {
        "ok": error_text is None,
        "stdout": buf_out.getvalue(),
        "result": result_text,
        "images": images,
        "error": error_text,
    },
    sys.stdout,
)
sys.stdout.write("\n")
"""


def run_example_code(source: str, *, timeout_s: int = 30) -> _Example:
    """Execute a docstring example in a scratch subprocess and capture stdout/result/PNGs."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("example source is empty")
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="gdsf-triage-example-") as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _RUN_EXAMPLE_HARNESS],
                input=json.dumps({"source": source}),
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "stdout": "",
                "result": None,
                "images": [],
                "error": f"Execution timed out after {timeout_s}s",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
    elapsed = round(time.perf_counter() - t0, 2)
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines:
        return {
            "ok": False,
            "stdout": proc.stdout or "",
            "result": None,
            "images": [],
            "error": (
                proc.stderr or f"subprocess exited with code {proc.returncode}"
            ).strip(),
            "elapsed_s": elapsed,
        }
    try:
        parsed = json.loads(lines[-1])
        parsed["elapsed_s"] = elapsed
        return parsed
    except ValueError:
        return {
            "ok": False,
            "stdout": proc.stdout or "",
            "result": None,
            "images": [],
            "error": (proc.stderr or "failed to parse example output").strip(),
            "elapsed_s": elapsed,
        }


# ---------------------------------------------------------------------------
# Library discovery, default build args, and skip_test parsing
# ---------------------------------------------------------------------------


def list_library_cells() -> list[str]:
    """Return every component factory name exported by `gf.components`."""
    import gdsfactory as gf
    from gdsfactory.get_factories import get_cells

    return sorted(get_cells([gf.components]).keys())


def build_cell(cell_name: str) -> Component:
    """Build `cell_name`, with its `triage_args.toml` arguments when it has any."""
    import gdsfactory as gf

    factory = getattr(gf.components, cell_name, None)
    if factory is None:
        raise LookupError(f"gf.components.{cell_name} not found")

    params = resolve_components(load_triage_args().get(cell_name, {}), gf.get_component)
    if not isinstance(params, dict):
        raise ValueError("expected cell parameters")
    return factory(**params)


def _parse_skip_test_set(py_path: Path) -> set[str]:
    """Extract top-level `skip_test = {...}` string literals via AST."""
    if not py_path.exists():
        return set()
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "skip_test":
                    try:
                        val = ast.literal_eval(node.value)
                        if isinstance(val, (set, frozenset, list, tuple)):
                            return {str(x) for x in val}
                    except (SyntaxError, ValueError):
                        return set()
    return set()


def load_skip_tests(root: Path = ROOT) -> dict[str, set[str]]:
    """Cells listed in `skip_test` in the ported GDS and netlist suites."""
    comp_dir = root / "tests/components"
    return {
        "gds": _parse_skip_test_set(comp_dir / "test_components.py"),
        "netlist": _parse_skip_test_set(comp_dir / "test_netlists.py"),
    }


# ---------------------------------------------------------------------------
# Live GDS and netlist reference checks
# ---------------------------------------------------------------------------


def _netlist_leaf(component: object) -> str:
    """A factory name's leaf, matching `tests/components/test_netlists.py`."""
    name = str(component)
    return name.split("@", 1)[0] if "@" in name else name.rsplit(".", 1)[-1]


def _netlist_structure(
    netlist: _Netlist,
) -> tuple[dict[str, int], list[str], list[dict[str, str]]]:
    """Extract sorted leaf instance counts, sorted port names, and net pairs."""
    instances = netlist.get("instances") or {}
    counts: dict[str, int] = {}
    for inst in instances.values():
        if isinstance(inst, dict):
            lf = _netlist_leaf(inst.get("component", ""))
            counts[lf] = counts.get(lf, 0) + 1
    counts = dict(sorted(counts.items()))

    ports = sorted(str(k) for k in (netlist.get("ports") or {}))

    nets: list[dict[str, str]] = []
    for net in netlist.get("nets") or []:
        if isinstance(net, dict):
            nets.append({"p1": str(net.get("p1", "")), "p2": str(net.get("p2", ""))})
        else:
            nets.append({"p1": str(net), "p2": ""})
    return counts, ports, nets


def _summarize_netlist_diff(
    ours_total_inst: int,
    ref_total_inst: int,
    ours_ports: int,
    ref_ports: int,
    ours_nets: int,
    ref_nets: int,
    instances_match: bool,
    ports_match: bool,
    nets_match: bool,
) -> str:
    if instances_match and ports_match and nets_match:
        return (
            f"identical to recorded netlist "
            f"({ours_total_inst} instances, {ours_ports} ports, {ours_nets} nets)"
        )
    parts = []
    if instances_match:
        parts.append(f"instances match ({ours_total_inst})")
    else:
        parts.append(
            f"instances: gdsfactory10 {ours_total_inst} vs ref {ref_total_inst}"
        )
    if ports_match:
        parts.append(f"ports match ({ours_ports})")
    else:
        parts.append(f"ports: gdsfactory10 {ours_ports} vs ref {ref_ports}")
    if nets_match:
        parts.append(f"nets match ({ours_nets})")
    else:
        parts.append(f"nets: gdsfactory10 {ours_nets} vs ref {ref_nets}")
    return ", ".join(parts)


def _compare_netlist_dicts(
    want_nl: _Netlist,
    got_nl: _Netlist,
    *,
    ref_path: str,
) -> _Comparison:
    """Compare two netlist dicts using the structure check of `test_netlists.py`."""
    ref_counts, ref_ports, ref_nets = _netlist_structure(want_nl)
    ours_counts, ours_ports, ours_nets = _netlist_structure(got_nl)

    instances_match = ours_counts == ref_counts
    ports_match = len(ours_ports) == len(ref_ports)
    nets_match = len(ours_nets) == len(ref_nets)
    same = instances_match and ports_match and nets_match

    ours_total_inst = sum(ours_counts.values())
    ref_total_inst = sum(ref_counts.values())

    instance_rows = [
        {
            "component": comp_leaf,
            "ours": ours_counts.get(comp_leaf, 0),
            "ref": ref_counts.get(comp_leaf, 0),
            "status": "same"
            if ours_counts.get(comp_leaf, 0) == ref_counts.get(comp_leaf, 0)
            else "differs",
        }
        for comp_leaf in sorted(set(ours_counts) | set(ref_counts))
    ]

    reason = _summarize_netlist_diff(
        ours_total_inst=ours_total_inst,
        ref_total_inst=ref_total_inst,
        ours_ports=len(ours_ports),
        ref_ports=len(ref_ports),
        ours_nets=len(ours_nets),
        ref_nets=len(ref_nets),
        instances_match=instances_match,
        ports_match=ports_match,
        nets_match=nets_match,
    )

    return {
        "status": "same" if same else "differs",
        "has_ref": True,
        "ref_path": ref_path,
        "reason": reason,
        "instances_match": instances_match,
        "ports_match": ports_match,
        "nets_match": nets_match,
        "summary": {
            "ref_instances": ref_total_inst,
            "ours_instances": ours_total_inst,
            "ref_ports": len(ref_ports),
            "ours_ports": len(ours_ports),
            "ref_nets": len(ref_nets),
            "ours_nets": len(ours_nets),
        },
        "instances": instance_rows,
        "ports": {
            "ours": ours_ports,
            "ref": ref_ports,
        },
        "nets": {
            "ours": ours_nets[:MAX_NETS_DISPLAY],
            "ref": ref_nets[:MAX_NETS_DISPLAY],
            "ours_total": len(ours_nets),
            "ref_total": len(ref_nets),
            "truncated": len(ours_nets) > MAX_NETS_DISPLAY
            or len(ref_nets) > MAX_NETS_DISPLAY,
        },
    }


def compare_netlist(
    cell_name: str,
    *,
    root: Path = ROOT,
    ref_dir: Path | None = None,
    comp: Component | None = None,
) -> _Comparison:
    """Compare `cell_name`'s netlist against its recorded gdsfactory netlist YAML."""
    if not SAFE_NAME_RE.match(cell_name):
        raise ValueError(f"invalid cell name: {cell_name!r}")

    netlist_dir = (
        ref_dir if ref_dir is not None else root / "tests/test-data-regression"
    )
    ref_path = netlist_dir / f"test_netlists_{cell_name}_.yml"
    if not ref_path.exists():
        return {
            "status": "no_ref",
            "has_ref": False,
            "ref_path": None,
            "reason": "no recorded reference netlist",
        }

    rel_ref = (
        str(ref_path.relative_to(root))
        if ref_path.is_relative_to(root)
        else str(ref_path)
    )

    try:
        import yaml
        from gdsfactory.get_netlist import legacy_namer

        if comp is None:
            try:
                comp = build_cell(cell_name)
            except LookupError as err:
                return {
                    "status": "error",
                    "has_ref": True,
                    "ref_path": rel_ref,
                    "reason": str(err),
                }

        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        want_nl: _Netlist = (
            yaml.load(ref_path.read_text(encoding="utf-8"), Loader=loader) or {}
        )
        got_nl: _Netlist = (
            comp.get_netlist(on_multi_connect="ignore", instance_namer=legacy_namer)
            or {}
        )
    except Exception as err:
        return {
            "status": "error",
            "has_ref": True,
            "ref_path": rel_ref,
            "reason": f"{type(err).__name__}: {err}",
        }

    return _compare_netlist_dicts(want_nl, got_nl, ref_path=rel_ref)


def check_netlist_ref_live(
    cell_names: list[str], *, root: Path = ROOT, ref_dir: Path | None = None
) -> dict[str, _Comparison]:
    """Compare netlists for `cell_names` against recorded reference netlists."""
    return {
        name: compare_netlist(name, root=root, ref_dir=ref_dir) for name in cell_names
    }


def _compare_labels(
    old_comp: Component, new_comp: Component, *, max_items: int = 200
) -> _LabelDiff:
    """Compare flattened text labels between `old_comp` (ref) and `new_comp` (ours)."""
    from gdsfactory.difftest import _labels

    old_flat = old_comp.copy_anonymous()
    old_flat.flatten()
    new_flat = new_comp.copy_anonymous()
    new_flat.flatten()
    old_labels = _labels(old_flat)
    new_labels = _labels(new_flat)
    only_ref = old_labels - new_labels
    only_ours = new_labels - old_labels
    common = old_labels & new_labels

    only_ref_total = sum(only_ref.values())
    only_ours_total = sum(only_ours.values())
    common_total = sum(common.values())
    differs = bool(only_ref_total or only_ours_total)

    def _serialize(
        counter: Counter[tuple[str, int, int, int, int]], side: str
    ) -> list[_Label]:
        rows: list[_Label] = []
        for (text, x_nm, y_nm, layer, datatype), count in sorted(counter.items()):
            rows.append(
                {
                    "text": text,
                    "layer": f"{layer}/{datatype}",
                    "x": round(x_nm / 1000.0, 6),
                    "y": round(y_nm / 1000.0, 6),
                    "count": int(count),
                    "present_in": side,
                }
            )
        return rows

    diff_rows = _serialize(only_ours, "run_only") + _serialize(only_ref, "ref_only")
    layers = sorted({row["layer"] for row in diff_rows})
    return {
        "differs": differs,
        "ref_total": sum(old_labels.values()),
        "ours_total": sum(new_labels.values()),
        "common_total": common_total,
        "only_ref_total": only_ref_total,
        "only_ours_total": only_ours_total,
        "layers": layers,
        "items": diff_rows[:max_items],
        "truncated": len(diff_rows) > max_items,
    }


def _format_label_diff_summary(label_diff: _LabelDiff) -> str:
    """Short human summary for a differing label diff dict."""
    parts: list[str] = []
    if label_diff.get("only_ours_total"):
        parts.append(f"{label_diff['only_ours_total']} only in gdsfactory10")
    if label_diff.get("only_ref_total"):
        parts.append(f"{label_diff['only_ref_total']} only in ref")
    counts = ", ".join(parts) or "labels differ"
    layers = label_diff.get("layers") or []
    if layers:
        layer_str = ", ".join(layers[:4])
        if len(layers) > 4:
            layer_str += f", +{len(layers) - 4} more"
        return f"{counts} on {layer_str}"
    return counts


def _format_gds_diff_reason(
    diff_res: DiffResult, label_diff: _LabelDiff | None = None
) -> str:
    """Format a concise reason string for a non-empty `gf.difftest.diff` result."""
    if diff_res.layers:
        total_xor = sum(layer.xor_area for layer in diff_res.layers)
        layer_summary = ", ".join(
            f"{l.layer[0]}/{l.layer[1]} ({l.xor_area:.4g} µm²)"
            for l in diff_res.layers[:4]
        )
        if len(diff_res.layers) > 4:
            layer_summary += f", +{len(diff_res.layers) - 4} more"
        reason = f"XOR {total_xor:.4g} µm² on {layer_summary}"
        if label_diff and label_diff.get("differs"):
            reason += f"; labels differ ({_format_label_diff_summary(label_diff)})"
        return reason
    if label_diff and label_diff.get("differs"):
        return f"labels only (geometry identical): {_format_label_diff_summary(label_diff)}"
    return "non-geometry difference (geometry identical, XOR 0 µm²)"


def _comparison_pool() -> ProcessPoolExecutor:
    # The parent has already built components. Forking now copies its LMDB
    # environment, including reader slots that belong to the parent process.
    return ProcessPoolExecutor(
        max_workers=min(os.cpu_count() or 4, 8),
        mp_context=multiprocessing.get_context("spawn"),
    )


def _diff_gds_worker(args: tuple[str, str, str]) -> tuple[str, _Comparison]:
    """Top-level worker for parallel Rust GDS diffing."""
    name, ref_path, out_path = args
    from gdsfactory.difftest import diff, read_top_cell

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = diff(ref_path, out_path)
    except Exception as err:
        return name, {"status": "error", "reason": f"{type(err).__name__}: {err}"}

    if res.has_differences:
        total_xor = sum(layer.xor_area for layer in res.layers)
        label_diff = None
        if not res.layers:
            try:
                label_diff = _compare_labels(
                    read_top_cell(ref_path), read_top_cell(out_path)
                )
            except Exception:
                label_diff = None
        return name, {
            "status": "differs",
            "xor_area": total_xor,
            "reason": _format_gds_diff_reason(res, label_diff),
        }
    return name, {
        "status": "same",
        "xor_area": 0.0,
        "reason": "identical to reference GDS",
    }


def check_gds_ref_live(
    cell_names: list[str], ref_dir: Path = REF_GDS_DIR
) -> dict[str, _Comparison]:
    """Run Rust `gf.difftest.diff` for `cell_names` against committed reference GDS."""
    import gdsfactory as gf

    results: dict[str, _Comparison] = {}
    jobs: list[tuple[str, str, str]] = []
    with tempfile.TemporaryDirectory(prefix="gdsf-triage-live-") as tmp:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name in cell_names:
                ref = ref_dir / f"{name}.gds"
                if not ref.exists():
                    results[name] = {
                        "status": "no_ref",
                        "reason": "no committed reference GDS",
                    }
                    continue
                try:
                    comp = build_cell(name)
                    out = os.path.join(tmp, f"{name}.gds")
                    gf.write_gds([comp], out)
                    jobs.append((name, str(ref), out))
                except Exception as err:
                    results[name] = {
                        "status": "error",
                        "reason": f"{type(err).__name__}: {err}",
                    }

        if len(jobs) > 4:
            with _comparison_pool() as ex:
                for name, res in ex.map(_diff_gds_worker, jobs, chunksize=8):
                    results[name] = res
        else:
            for job in jobs:
                name, res = _diff_gds_worker(job)
                results[name] = res
    return results


_UPSTREAM_BATCH_SCRIPT = r"""
import json, pathlib, sys
import gdsfactory as gf
import kfactory as kf

kf.config.write_kfactory_settings = False
try:
    gf.gpdk.PDK.activate()
except Exception:
    try:
        gf.gpdk.get_generic_pdk().activate()
    except Exception:
        pass

req = json.load(sys.stdin)
out_dir = pathlib.Path(req["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
results = {}
for name, spec in req["cells"].items():
    fn = getattr(gf.components, name, None)
    if fn is None:
        results[name] = {"status": "missing", "reason": "not in gdsfactory9 gf.components"}
        continue
    def resolve(value):
        if isinstance(value, dict):
            if set(value) == {"__gdsf_component__"}:
                return gf.get_component(value["__gdsf_component__"])
            return {k: resolve(v) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v) for v in value]
        return value

    params = resolve(dict(spec.get("params") or {}))
    try:
        comp = fn(**params)
    except Exception as err:
        results[name] = {"status": "build_error", "reason": f"gdsfactory9 build failed: {type(err).__name__}: {err}"}
        continue
    entry = {"status": "ok"}
    if spec.get("gds"):
        try:
            gds_path = out_dir / f"{name}.gds"
            comp.write_gds(str(gds_path))
            entry["gds"] = str(gds_path)
        except Exception as err:
            entry["gds_error"] = f"gdsfactory9 write_gds failed: {type(err).__name__}: {err}"
    if spec.get("netlist"):
        try:
            nl = comp.get_netlist()
            entry["netlist"] = nl if isinstance(nl, dict) else None
            if not isinstance(nl, dict):
                entry["netlist_error"] = "gdsfactory9 component.get_netlist() returned non-dict"
        except Exception as err:
            entry["netlist_error"] = f"gdsfactory9 component.get_netlist() raised {type(err).__name__}: {err}"
    results[name] = entry

json.dump(results, sys.stdout)
sys.stdout.write("\n")
"""


def fetch_upstream_fallback(
    need_gds: set[str],
    need_netlist: set[str],
    *,
    out_dir: Path,
    root: Path = ROOT,
    timeout_s: int = 180,
) -> dict[str, _Fallback]:
    """Batch-build missing-reference cells in one `upstream/.venv` subprocess."""
    targets = sorted(need_gds | need_netlist)
    if not targets or not upstream_available():
        return {}
    import upstream

    py = upstream.python()
    if py is None:
        return {}

    payload = {
        "out_dir": str(out_dir),
        "cells": {
            name: {
                "params": upstream_default_params(name),
                "gds": name in need_gds,
                "netlist": name in need_netlist,
            }
            for name in targets
        },
    }
    try:
        proc = subprocess.run(
            [str(py), "-c", _UPSTREAM_BATCH_SCRIPT],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=str(root),
        )
    except Exception:
        return {}
    if proc.returncode != 0:
        return {}
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return {}
    try:
        parsed = json.loads(lines[-1])
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def check_all_live(
    cell_names: list[str],
    *,
    root: Path = ROOT,
    ref_gds_dir: Path | None = None,
    ref_netlist_dir: Path | None = None,
) -> tuple[dict[str, _Comparison], dict[str, _Comparison]]:
    """Build every cell once, compare netlists, and run parallel Rust GDS diffs.

    Cells without a committed reference GDS or recorded netlist fall back to a
    single batched `upstream/.venv` subprocess when the oracle is installed.
    """
    import gdsfactory as gf
    from gdsfactory.get_netlist import legacy_namer

    gds_dir = (
        ref_gds_dir
        if ref_gds_dir is not None
        else root / "vendor/gdsfactory-test-data/gds"
    )
    nl_dir = (
        ref_netlist_dir
        if ref_netlist_dir is not None
        else root / "tests/test-data-regression"
    )

    gds_results: dict[str, _Comparison] = {}
    nl_results: dict[str, _Comparison] = {}
    gds_jobs: list[tuple[str, str, str]] = []
    need_up_gds: set[str] = set()
    need_up_nl: set[str] = set()
    built_ours_gds: dict[str, str] = {}
    built_ours_nl: dict[str, _Netlist] = {}

    with tempfile.TemporaryDirectory(prefix="gdsf-triage-all-") as tmp:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name in cell_names:
                ref_gds = gds_dir / f"{name}.gds"
                ref_nl = nl_dir / f"test_netlists_{name}_.yml"
                try:
                    comp = build_cell(name)
                except Exception as err:
                    err_msg = f"{type(err).__name__}: {err}"
                    gds_results[name] = {"status": "error", "reason": err_msg}
                    nl_results[name] = {"status": "error", "reason": err_msg}
                    continue

                if ref_gds.exists():
                    try:
                        out = os.path.join(tmp, f"{name}.gds")
                        gf.write_gds([comp], out)
                        gds_jobs.append((name, str(ref_gds), out))
                    except Exception as err:
                        gds_results[name] = {
                            "status": "error",
                            "reason": f"{type(err).__name__}: {err}",
                        }
                else:
                    try:
                        out = os.path.join(tmp, f"{name}.gds")
                        gf.write_gds([comp], out)
                        built_ours_gds[name] = out
                        need_up_gds.add(name)
                    except Exception as err:
                        gds_results[name] = {
                            "status": "error",
                            "reason": f"{type(err).__name__}: {err}",
                        }

                if ref_nl.exists():
                    nl_results[name] = compare_netlist(
                        name, root=root, ref_dir=nl_dir, comp=comp
                    )
                else:
                    need_up_nl.add(name)
                    try:
                        built_ours_nl[name] = (
                            comp.get_netlist(
                                on_multi_connect="ignore", instance_namer=legacy_namer
                            )
                            or {}
                        )
                    except Exception as err:
                        nl_results[name] = {
                            "status": "error",
                            "reason": f"{type(err).__name__}: {err}",
                        }
                        need_up_nl.discard(name)

        # Single batched gdsfactory9 fallback for any cells lacking committed refs.
        up_batch = fetch_upstream_fallback(
            need_up_gds,
            need_up_nl,
            out_dir=Path(tmp) / "upstream_ref",
            root=root,
        )

        for name in sorted(need_up_gds):
            up_entry = up_batch.get(name)
            if up_entry is None:
                gds_results[name] = {
                    "status": "no_ref",
                    "reason": "no committed reference GDS",
                }
            elif up_entry.get("status") != "ok":
                gds_results[name] = {
                    "status": "no_ref",
                    "reason": up_entry.get("reason", "no gdsfactory9 GDS"),
                }
            elif up_entry.get("gds"):
                gds_jobs.append((name, str(up_entry["gds"]), built_ours_gds[name]))
            else:
                gds_results[name] = {
                    "status": "no_ref",
                    "reason": up_entry.get("gds_error", "gdsfactory9 write_gds failed"),
                }

        for name in sorted(need_up_nl):
            up_entry = up_batch.get(name)
            if up_entry is None:
                nl_results[name] = {
                    "status": "no_ref",
                    "has_ref": False,
                    "ref_path": None,
                    "reason": "no recorded reference netlist",
                }
            elif up_entry.get("status") != "ok":
                nl_results[name] = {
                    "status": "no_ref",
                    "has_ref": False,
                    "ref_path": None,
                    "reason": up_entry.get("reason", "no gdsfactory9 netlist"),
                }
            elif isinstance(up_entry.get("netlist"), dict):
                nl_results[name] = _compare_netlist_dicts(
                    up_entry["netlist"],
                    built_ours_nl[name],
                    ref_path="gdsfactory9 (live get_netlist)",
                )
            else:
                nl_results[name] = {
                    "status": "no_ref",
                    "has_ref": False,
                    "ref_path": None,
                    "reason": up_entry.get(
                        "netlist_error", "gdsfactory9 component.get_netlist() failed"
                    ),
                }

        if len(gds_jobs) > 4:
            with _comparison_pool() as ex:
                for name, res in ex.map(_diff_gds_worker, gds_jobs, chunksize=8):
                    gds_results[name] = res
        else:
            for job in gds_jobs:
                name, res = _diff_gds_worker(job)
                gds_results[name] = res

    return gds_results, nl_results


# ---------------------------------------------------------------------------
# On-demand per-cell randomized parity check
# ---------------------------------------------------------------------------


def parse_cell_parity_output(
    cell_name: str,
    returncode: int,
    output: str,
    *,
    examples: int,
    seed: int,
    elapsed_s: float,
) -> _ParityRun:
    """Parse stdout/stderr from `test_upstream_parity.py` for a single cell."""
    repro = f"just parity-cell {cell_name} {examples} --hypothesis-seed={seed}"
    trimmed = output[-8000:] if len(output) > 8000 else output

    if "GDSF_PARITY_CELLS names unknown cells" in output:
        return {
            "cell": cell_name,
            "status": "no_ref",
            "reason": f"{cell_name} is excluded from or absent in gdsfactory9 parity",
            "examples": examples,
            "seed": seed,
            "elapsed_s": round(elapsed_s, 2),
            "repro": repro,
            "output": trimmed,
        }

    if returncode == 0:
        has_sliver = "sliver-scale geometry divergence (tolerated)" in output
        reason = (
            f"{examples} examples passed (with tolerated sliver, seed {seed})"
            if has_sliver
            else f"{examples} examples passed (seed {seed})"
        )
        return {
            "cell": cell_name,
            "status": "same",
            "reason": reason,
            "examples": examples,
            "seed": seed,
            "elapsed_s": round(elapsed_s, 2),
            "repro": repro,
            "output": trimmed,
        }

    # Prefer the structured `parity divergences:\n  <cell>: <detail>` line.
    m_line = re.search(
        rf"^\s*(?:E\s+)?{re.escape(cell_name)}:\s*(.+)$",
        output,
        re.MULTILINE,
    )
    if m_line and "parity divergences:" in output:
        return {
            "cell": cell_name,
            "status": "differs",
            "reason": m_line.group(1).strip(),
            "examples": examples,
            "seed": seed,
            "elapsed_s": round(elapsed_s, 2),
            "repro": repro,
            "output": trimmed,
        }

    for line in output.splitlines():
        if "assert not {" in line:
            parsed = _extract_parity_dict(line)
            if cell_name in parsed:
                return {
                    "cell": cell_name,
                    "status": "differs",
                    "reason": parsed[cell_name],
                    "examples": examples,
                    "seed": seed,
                    "elapsed_s": round(elapsed_s, 2),
                    "repro": repro,
                    "output": trimmed,
                }

    err_lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    err_hint = next(
        (ln[2:].strip() for ln in reversed(err_lines) if ln.startswith("E ")),
        err_lines[-1] if err_lines else f"pytest exited with code {returncode}",
    )
    return {
        "cell": cell_name,
        "status": "error",
        "reason": err_hint[:300],
        "examples": examples,
        "seed": seed,
        "elapsed_s": round(elapsed_s, 2),
        "repro": repro,
        "output": trimmed,
    }


def run_cell_parity(
    cell_name: str,
    *,
    examples: int = 100,
    seed: int | None = None,
    root: Path = ROOT,
    timeout_s: int = 600,
) -> _ParityRun:
    """Run `ported/tests/components/test_upstream_parity.py` for one cell."""
    if not SAFE_NAME_RE.match(cell_name):
        raise ValueError(f"invalid cell name: {cell_name!r}")
    if not isinstance(examples, int) or examples < 1 or examples > 5000:
        raise ValueError("examples must be an integer between 1 and 5000")

    chosen_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
    t0 = time.perf_counter()

    # Auto-provision `upstream/.venv` if missing, matching `just parity-cell`.
    ok_up, up_out = ensure_upstream_venv(root, timeout_s=timeout_s)
    if not ok_up:
        elapsed = time.perf_counter() - t0
        return {
            "cell": cell_name,
            "status": "error",
            "reason": "failed to provision upstream/.venv (see output)",
            "examples": examples,
            "seed": chosen_seed,
            "elapsed_s": round(elapsed, 2),
            "repro": f"just parity-cell {cell_name} {examples} --hypothesis-seed={chosen_seed}",
            "output": up_out,
        }

    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env["GDSF_PARITY_CELLS"] = cell_name
    env["GDSF_PARITY_EXAMPLES"] = str(examples)

    try:
        proc = subprocess.run(
            [
                "uv",
                "run",
                "--group",
                "test",
                "pytest",
                "tests/components/test_upstream_parity.py",
                "-q",
                "-p",
                "no:randomly",
                f"--hypothesis-seed={chosen_seed}",
            ],
            cwd=root / "ported",
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as err:
        elapsed = time.perf_counter() - t0
        out = (
            ((err.stdout or "") if isinstance(err.stdout, str) else "")
            + "\n"
            + ((err.stderr or "") if isinstance(err.stderr, str) else "")
        )
        return {
            "cell": cell_name,
            "status": "error",
            "reason": f"timed out after {timeout_s}s",
            "examples": examples,
            "seed": chosen_seed,
            "elapsed_s": round(elapsed, 2),
            "repro": f"just parity-cell {cell_name} {examples} --hypothesis-seed={chosen_seed}",
            "output": out[-8000:],
        }

    elapsed = time.perf_counter() - t0
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return parse_cell_parity_output(
        cell_name,
        proc.returncode,
        combined,
        examples=examples,
        seed=chosen_seed,
        elapsed_s=elapsed,
    )


# ---------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------


def collect(
    *,
    root: Path = ROOT,
    parity_log: Path | None = None,
    live_gds: bool = False,
    live_netlist: bool | None = None,
    include_all_cells: bool | None = None,
    include_recorded: bool | None = None,
    cached_live: tuple[dict[str, _Comparison], dict[str, _Comparison]] | None = None,
    cached_parity: dict[str, _ParityRun] | None = None,
    only_cells: set[str] | None = None,
) -> _Report:
    """Gather all divergences, errors, stale entries, skips and API review items."""
    resolved_parity_log = (
        parity_log if parity_log is not None else root / "target/parity.log"
    )
    div_path = root / "divergences.toml"
    docs_div_dir = root / "docs/migration/divergences"
    ledger_path = root / "ported/tests/LEDGER.md"
    mirror_path = root / "mirror.toml"
    ref_dir = root / "vendor/gdsfactory-test-data/gds"
    netlist_dir = root / "tests/test-data-regression"

    include_all = (
        root.resolve() == ROOT.resolve()
        if include_all_cells is None
        else include_all_cells
    )
    use_recorded = (not include_all) if include_recorded is None else include_recorded

    accepted = divmod.load(div_path) if div_path.exists() else {}
    model_pages = load_model_pages(docs_div_dir, accepted)
    # The parity log is read whenever it exists, from `--parity-log` or else
    # the default (`target/parity.log`), so a local scan shows the same checks
    # as the CI export when the same input is on disk; `sources` names what
    # was read.
    ledger_meta, ledger_failures = (
        parse_ledger_failures(ledger_path) if use_recorded else ({}, [])
    )
    parity_details = parse_parity_log_details(resolved_parity_log)
    parity_seed = parity_details["seed"]
    parity_log_cells = parity_details["divergences"]
    parity_log_slivers = parity_details["slivers"]
    parity_log_advisory = parity_details["advisory"]
    parity_checked = bool(parity_details["exists"])
    api_review = load_api_review(mirror_path)
    mirrors = scan_mirrors(root)
    skip_tests = load_skip_tests(root)

    # Index observed findings by cell and check.
    observed: dict[str, dict[str, _Check]] = {}
    other_failures: list[dict[str, str]] = []

    def put_obs(cell: str, check: str, status: str, reason: str) -> None:
        observed.setdefault(cell, {})[check] = {"status": status, "reason": reason}

    # 1. Ported test ledger
    for fail in ledger_failures:
        test_id = fail["test"]
        reason = fail["reason"]
        m_gds = re.search(r"::test_gds\[([^\]]+)\]$", test_id)
        m_net = re.search(r"::test_netlists\[([^\]]+)\]$", test_id)
        if m_gds:
            status = "stale" if "stale entry" in reason else "differs"
            put_obs(m_gds.group(1), "gds", status, reason)
        elif m_net:
            status = "stale" if "stale entry" in reason else "differs"
            put_obs(m_net.group(1), "netlist", status, reason)
        elif test_id.endswith("::test_parity_divergences"):
            parsed = _extract_parity_dict(reason)
            if parsed:
                for cell, detail in parsed.items():
                    put_obs(cell, "parity", "differs", detail)
            else:
                other_failures.append(fail)
        else:
            other_failures.append(fail)

    # 2. Parity sweep log (explicit --parity-log or recorded snapshot)
    for cell in parity_log_slivers:
        put_obs(cell, "parity", "ok", "sliver-scale divergence (tolerated)")
    for cell, outcome in parity_log_advisory.items():
        put_obs(cell, "parity", "no_ref", f"{outcome} (tolerated)")
    for cell, detail in parity_log_cells.items():
        put_obs(cell, "parity", "differs", detail)

    library_cells = list_library_cells() if include_all else []
    all_cells = sorted(set(library_cells) | set(accepted) | set(observed))

    # 3. Live GDS & netlist checks (all cells when `include_all`, else accepted + observed)
    run_live_netlist = live_gds if live_netlist is None else live_netlist
    live_checked = False
    live_netlist_checked = False
    gds_live_results: dict[str, _Comparison] = {}
    nl_live_results: dict[str, _Comparison] = {}

    if cached_live is not None:
        gds_live_results, nl_live_results = cached_live
        live_checked = bool(gds_live_results)
        live_netlist_checked = bool(nl_live_results)
    elif include_all and (live_gds or run_live_netlist):
        gds_live_results, nl_live_results = check_all_live(
            all_cells,
            root=root,
            ref_gds_dir=ref_dir,
            ref_netlist_dir=netlist_dir,
        )
        live_checked = True
        live_netlist_checked = True
    else:
        if live_gds:
            live_targets = sorted(
                {n for n, e in accepted.items() if "gds" in e["checks"]}
                | {n for n, ch in observed.items() if "gds" in ch}
            )
            gds_live_results = check_gds_ref_live(live_targets, ref_dir=ref_dir)
            live_checked = True
        if run_live_netlist:
            netlist_targets = sorted(
                {n for n, e in accepted.items() if "netlist" in e["checks"]}
                | {n for n, ch in observed.items() if "netlist" in ch}
            )
            nl_live_results = check_netlist_ref_live(
                netlist_targets, root=root, ref_dir=netlist_dir
            )
            live_netlist_checked = True

    for name, res in gds_live_results.items():
        st = res["status"]
        if st == "same":
            if name in accepted and "gds" in accepted[name]["checks"]:
                put_obs(name, "gds", "stale", "now matches reference GDS")
            else:
                put_obs(name, "gds", "ok", res["reason"])
        elif st in {"differs", "error", "no_ref"}:
            put_obs(name, "gds", st, res["reason"])

    for name, res in nl_live_results.items():
        st = res["status"]
        if st == "same":
            if name in accepted and "netlist" in accepted[name]["checks"]:
                put_obs(name, "netlist", "stale", "now matches recorded netlist")
            else:
                put_obs(name, "netlist", "ok", res["reason"])
        elif st == "differs":
            # Same component instances with different ports/nets is a direct
            # connectivity divergence; different component instances is a
            # decomposition difference.
            if res.get("instances_match", True):
                put_obs(name, "netlist", "differs", res["reason"])
            else:
                put_obs(name, "netlist", "decomp", res["reason"])
        elif st in {"error", "no_ref"}:
            put_obs(name, "netlist", st, res["reason"])

    for name, res in (cached_parity or {}).items():
        st = res.get("status", "")
        if st == "same":
            if name in accepted and "parity" in accepted[name]["checks"]:
                put_obs(
                    name,
                    "parity",
                    "stale",
                    res.get("reason") or "now passes randomized parity",
                )
            else:
                put_obs(
                    name,
                    "parity",
                    "ok",
                    res.get("reason") or "passed randomized parity",
                )
        elif st in {"differs", "error", "no_ref"}:
            put_obs(name, "parity", st, res.get("reason", ""))

    # Join observed findings with `divergences.toml`.
    all_cells = (
        sorted(only_cells)
        if only_cells is not None
        else sorted(set(all_cells) | set(observed))
    )
    up_ok = upstream_available()
    items: list[_Cell] = []

    for name in all_cells:
        div = accepted.get(name)
        div_checks = set(div["checks"]) if div else set()
        obs = observed.get(name, {})
        has_ref_gds = (ref_dir / f"{name}.gds").exists()
        has_ref_nl = (netlist_dir / f"test_netlists_{name}_.yml").exists()

        checks: dict[str, _Check] = {}
        has_unaccepted = False
        has_stale = False
        has_decomp = False
        has_no_ref = False

        for check in CHECK_ORDER:
            in_toml = check in div_checks
            ob = obs.get(check)
            if ob is None:
                if in_toml:
                    checks[check] = {
                        "status": "accepted",
                        "accepted": True,
                        "reason": "",
                    }
                elif include_all and check == "gds" and not has_ref_gds:
                    has_no_ref = True
                    checks[check] = {
                        "status": "no_ref",
                        "accepted": False,
                        "reason": "no committed reference GDS",
                    }
                elif include_all and check == "netlist" and not has_ref_nl:
                    has_no_ref = True
                    checks[check] = {
                        "status": "no_ref",
                        "accepted": False,
                        "reason": "no recorded reference netlist",
                    }
                elif check == "parity" and parity_checked:
                    pass_msg = (
                        f"passed parity sweep (seed {parity_seed})"
                        if parity_seed is not None
                        else "passed parity sweep"
                    )
                    checks[check] = {
                        "status": "ok",
                        "accepted": False,
                        "reason": pass_msg,
                    }
                elif include_all and (
                    (check == "parity" and not use_recorded and not parity_checked)
                    or (check == "gds" and not live_checked and not use_recorded)
                    or (
                        check == "netlist"
                        and not live_netlist_checked
                        and not use_recorded
                    )
                ):
                    checks[check] = {
                        "status": "not_run",
                        "accepted": False,
                        "reason": "",
                    }
                else:
                    checks[check] = {"status": "ok", "accepted": False, "reason": ""}
                continue

            ob_status = ob["status"]
            ob_reason = ob["reason"]
            if ob_status in {"unexpected", "stale"}:
                if in_toml:
                    has_stale = True
                    checks[check] = {
                        "status": "stale",
                        "accepted": True,
                        "reason": ob_reason,
                    }
                else:
                    checks[check] = {
                        "status": "ok",
                        "accepted": False,
                        "reason": ob_reason,
                    }
            elif ob_status == "error":
                has_unaccepted = True
                checks[check] = {
                    "status": "error",
                    "accepted": in_toml,
                    "reason": ob_reason,
                }
            elif ob_status in {"differs", "diverges"}:
                if in_toml:
                    checks[check] = {
                        "status": "accepted",
                        "accepted": True,
                        "reason": ob_reason,
                    }
                else:
                    has_unaccepted = True
                    checks[check] = {
                        "status": "differs",
                        "accepted": False,
                        "reason": ob_reason,
                    }
            elif ob_status == "decomp":
                if in_toml:
                    checks[check] = {
                        "status": "accepted",
                        "accepted": True,
                        "reason": ob_reason,
                    }
                else:
                    has_decomp = True
                    checks[check] = {
                        "status": "decomp",
                        "accepted": False,
                        "reason": ob_reason,
                    }
            elif ob_status == "no_ref":
                if in_toml:
                    checks[check] = {
                        "status": "accepted",
                        "accepted": True,
                        "reason": ob_reason,
                    }
                else:
                    has_no_ref = True
                    checks[check] = {
                        "status": "no_ref",
                        "accepted": False,
                        "reason": ob_reason,
                    }
            else:
                checks[check] = {
                    "status": ob_status,
                    "accepted": in_toml,
                    "reason": ob_reason,
                }

        if has_unaccepted:
            bucket = "needs_decision"
        elif has_stale:
            bucket = "stale"
        elif div is not None:
            bucket = "accepted"
        elif has_decomp:
            bucket = "decomp"
        elif has_no_ref:
            bucket = "no_ref"
        elif include_all or only_cells is not None:
            bucket = "ok"
        else:
            continue

        items.append(
            {
                "name": name,
                "bucket": bucket,
                "divergence": div,
                "checks": checks,
                "has_ref_gds": has_ref_gds,
                "has_ref_netlist": has_ref_nl,
                "test_skipped": {
                    "gds": name in skip_tests["gds"],
                    "netlist": name in skip_tests["netlist"],
                },
                "parity_run": (cached_parity or {}).get(name),
                "upstream_available": up_ok,
                "repro": {
                    "parity": f"just parity-cell {name}",
                    "gds": f"just test-ported -k 'test_gds and {name}'",
                    "netlist": f"just test-ported -k 'test_netlists and {name}'",
                },
            }
        )

    bucket_rank = {
        "needs_decision": 0,
        "stale": 1,
        "accepted": 2,
        "decomp": 3,
        "no_ref": 4,
        "ok": 5,
    }
    items.sort(key=lambda item: (bucket_rank[item["bucket"]], item["name"]))

    summary = {
        "needs_decision": sum(1 for i in items if i["bucket"] == "needs_decision"),
        "stale": sum(1 for i in items if i["bucket"] == "stale"),
        "accepted": sum(1 for i in items if i["bucket"] == "accepted"),
        "decomp": sum(1 for i in items if i["bucket"] == "decomp"),
        "no_ref": sum(1 for i in items if i["bucket"] == "no_ref"),
        "ok": sum(1 for i in items if i["bucket"] == "ok"),
        "total_cells": len(items),
        "other_failures": len(other_failures),
        "api_review": len(api_review),
        "mirrors_total": len(mirrors),
        "mirrors_review": sum(1 for m in mirrors if m["bucket"] == "review"),
        "mirrors_type_divergence": sum(1 for m in mirrors if m.get("type_divergence")),
        "mirrors_pending": sum(1 for m in mirrors if m["bucket"] == "pending"),
        "mirrors_diverged": sum(1 for m in mirrors if m["bucket"] == "diverged"),
        "mirrors_clean": sum(1 for m in mirrors if m["bucket"] == "clean"),
        "mirrors_with_example": sum(1 for m in mirrors if m.get("example")),
    }

    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "summary": summary,
        "sources": {
            "total_cells": len(items),
            "include_all_cells": include_all,
            "include_recorded": use_recorded,
            "divergences_toml": len(accepted),
            "ledger": ledger_meta or None,
            "parity_log": resolved_parity_log.name if parity_checked else None,
            "parity_log_path": _display_path(resolved_parity_log, root)
            if parity_checked
            else None,
            "parity_seed": parity_seed,
            "parity_checked": parity_checked,
            "live_gds_checked": live_checked,
            "live_netlist_checked": live_netlist_checked,
            "live_checked_cells": len(gds_live_results) or len(nl_live_results),
            "upstream_available": up_ok,
            "status_url": _status_url(),
        },
        "kinds": divmod.KINDS,
        "check_names": list(CHECK_ORDER),
        "model_pages": model_pages,
        "cells": items,
        "other_failures": other_failures,
        "api_review": api_review,
        "mirrors": mirrors,
    }


# ---------------------------------------------------------------------------
# On-demand visual & metrics inspection
# ---------------------------------------------------------------------------


def _serialize_ports(
    ports: Sequence[Port | _ReferencePort], *, is_ours: bool
) -> dict[str, _Port]:
    from gdsfactory._gdsf import Port

    out: dict[str, _Port] = {}
    for p in ports:
        if is_ours:
            assert isinstance(p, Port)
            out[p.name] = {
                "x": round(float(p.x), 4),
                "y": round(float(p.y), 4),
                "width": round(float(p.width), 4),
                "orientation": round(float(p.orientation), 2),
            }
        else:
            assert isinstance(p, dict)
            center = p.get("center", [p.get("x", 0.0), p.get("y", 0.0)])
            out[p["name"]] = {
                "x": round(float(center[0]), 4),
                "y": round(float(center[1]), 4),
                "width": round(float(p.get("width", 0.0)), 4),
                "orientation": round(float(p.get("orientation", 0.0)), 2),
            }
    return out


def _compare_ports(ours: dict[str, _Port], theirs: dict[str, _Port]) -> list[_PortDiff]:
    rows: list[_PortDiff] = []
    for name in sorted(set(ours) | set(theirs)):
        a = ours.get(name)
        b = theirs.get(name)
        if a is None:
            rows.append(
                {"name": name, "status": "missing_in_gdsf", "ours": None, "theirs": b}
            )
        elif b is None:
            rows.append(
                {"name": name, "status": "extra_in_gdsf", "ours": a, "theirs": None}
            )
        else:
            dx = abs(a["x"] - b["x"])
            dy = abs(a["y"] - b["y"])
            dw = abs(a["width"] - b["width"])
            da = abs((a["orientation"] - b["orientation"] + 180) % 360 - 180)
            same = dx <= 0.002 and dy <= 0.002 and dw <= 0.002 and da <= 0.01
            rows.append(
                {
                    "name": name,
                    "status": "same" if same else "differs",
                    "ours": a,
                    "theirs": b,
                    "delta": {
                        "dx": round(dx, 4),
                        "dy": round(dy, 4),
                        "dw": round(dw, 4),
                        "da": round(da, 2),
                    },
                }
            )
    return rows


def inspect_cell(
    cell_name: str,
    *,
    source: str = "auto",
    refresh: bool = False,
    root: Path = ROOT,
    cache_dir: Path = CACHE_DIR,
) -> _Inspection:
    """Build `cell_name`, diff against ref GDS or gdsfactory9 oracle, and render PNGs."""
    if not SAFE_NAME_RE.match(cell_name):
        raise ValueError(f"invalid cell name: {cell_name!r}")

    ref_path = root / "vendor/gdsfactory-test-data/gds" / f"{cell_name}.gds"
    has_ref = ref_path.exists()
    has_up = upstream_available()

    if source == "auto":
        chosen = "ref" if has_ref else ("upstream" if has_up else "ref")
    elif source in {"ref", "upstream"}:
        chosen = source
    else:
        raise ValueError(f"unknown source {source!r}")

    cell_cache = cache_dir / chosen / cell_name
    meta_path = cell_cache / "meta.json"
    if not refresh and meta_path.exists():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        needs_label_upgrade = (
            bool(cached.get("has_differences")) and "labels" not in cached
        )
        if not needs_label_upgrade:
            nl_cached = cached.get("netlist")
            needs_nl_upgrade = nl_cached is None or (
                nl_cached.get("status") == "no_ref"
                and has_up
                and "upstream" not in str(nl_cached.get("reason", ""))
            )
            if needs_nl_upgrade:
                nl = compare_netlist(cell_name, root=root)
                if nl.get("status") == "no_ref" and has_up:
                    try:
                        from gdsfactory.get_netlist import legacy_namer

                        import upstream

                        up = upstream.build(
                            f"gdsfactory.components.{cell_name}",
                            upstream_default_params(cell_name),
                            name=cell_name,
                            out_dir=str(cell_cache),
                        )
                        if isinstance(up.get("netlist"), dict):
                            got_nl: _Netlist = (
                                build_cell(cell_name).get_netlist(
                                    on_multi_connect="ignore",
                                    instance_namer=legacy_namer,
                                )
                                or {}
                            )
                            nl = _compare_netlist_dicts(
                                up["netlist"],
                                got_nl,
                                ref_path="gdsfactory9 (live get_netlist)",
                            )
                        else:
                            nl = {
                                "status": "no_ref",
                                "has_ref": False,
                                "ref_path": None,
                                "reason": "gdsfactory9 component.get_netlist() raised / returned None",
                            }
                    except Exception as err:
                        nl = {
                            "status": "no_ref",
                            "has_ref": False,
                            "ref_path": None,
                            "reason": f"gdsfactory9 fallback failed: {type(err).__name__}: {err}",
                        }
                cached["netlist"] = nl
                meta_path.write_text(
                    json.dumps(cached, indent=2) + "\n", encoding="utf-8"
                )
            cached["cached"] = True
            return cached

    _mkdir_p(cell_cache)

    import gdsfactory as gf
    from gdsfactory.difftest import _xor_region, diff, read_top_cell, xor_metrics

    ours_gds = cell_cache / "ours.gds"
    xor_gds = cell_cache / "xor.gds"
    ours_png = cell_cache / "ours.png"
    ref_png = cell_cache / "ref.png"
    xor_png = cell_cache / "xor.png"

    try:
        ours_comp = build_cell(cell_name)
        gf.write_gds([ours_comp], str(ours_gds))
        gf.plot(
            str(ours_gds),
            out=str(ours_png),
            width=640,
            height=480,
            theme="dark",
            show=False,
        )
    except Exception as err:
        return {
            "cell": cell_name,
            "source": chosen,
            "available_sources": [
                s for s, ok in (("ref", has_ref), ("upstream", has_up)) if ok
            ],
            "error": f"gdsfactory10 build failed: {type(err).__name__}: {err}",
        }

    netlist_diff: _Comparison = compare_netlist(cell_name, root=root, comp=ours_comp)

    port_diff: list[_PortDiff] | None = None
    ref_label = "Reference GDS"
    actual_ref_gds: Path

    if chosen == "ref":
        if not has_ref:
            return {
                "cell": cell_name,
                "source": chosen,
                "available_sources": [
                    s for s, ok in (("ref", has_ref), ("upstream", has_up)) if ok
                ],
                "error": f"No committed reference GDS at {ref_path.relative_to(root)}",
                "images": {"ours": f"/api/cache/{chosen}/{cell_name}/ours.png"},
                "netlist": netlist_diff,
            }
        actual_ref_gds = ref_path
        if netlist_diff.get("status") == "no_ref" and has_up:
            from gdsfactory.get_netlist import legacy_namer

            import upstream

            try:
                up = upstream.build(
                    f"gdsfactory.components.{cell_name}",
                    upstream_default_params(cell_name),
                    name=cell_name,
                    out_dir=str(cell_cache),
                )
                if isinstance(up.get("netlist"), dict):
                    got_nl: _Netlist = (
                        ours_comp.get_netlist(
                            on_multi_connect="ignore", instance_namer=legacy_namer
                        )
                        or {}
                    )
                    netlist_diff = _compare_netlist_dicts(
                        up["netlist"],
                        got_nl,
                        ref_path="gdsfactory9 (live get_netlist)",
                    )
                else:
                    netlist_diff = {
                        "status": "no_ref",
                        "has_ref": False,
                        "ref_path": None,
                        "reason": "gdsfactory9 component.get_netlist() raised / returned None",
                    }
            except Exception as err:
                netlist_diff = {
                    "status": "no_ref",
                    "has_ref": False,
                    "ref_path": None,
                    "reason": f"gdsfactory9 fallback failed: {type(err).__name__}: {err}",
                }
    else:
        if not has_up:
            ok_up, up_err = ensure_upstream_venv(root)
            if not ok_up or not upstream_available():
                return {
                    "cell": cell_name,
                    "source": chosen,
                    "available_sources": [
                        s for s, ok in (("ref", has_ref), ("upstream", False)) if ok
                    ],
                    "error": f"Failed to provision upstream/.venv: {up_err[-400:]}"
                    if up_err
                    else "gdsfactory9 oracle could not be provisioned",
                    "images": {"ours": f"/api/cache/{chosen}/{cell_name}/ours.png"},
                    "netlist": netlist_diff,
                }
            has_up = True
        import upstream

        try:
            up = upstream.build(
                f"gdsfactory.components.{cell_name}",
                upstream_default_params(cell_name),
                name=cell_name,
                out_dir=str(cell_cache),
            )
            actual_ref_gds = Path(up["gds"])
            ref_label = "gdsfactory9"
            port_diff = _compare_ports(
                _serialize_ports(list(ours_comp.ports), is_ours=True),
                _serialize_ports(list(up.get("ports", [])), is_ours=False),
            )
            up_nl = up.get("netlist")
            if isinstance(up_nl, dict):
                from gdsfactory.get_netlist import legacy_namer

                got_nl: _Netlist = (
                    ours_comp.get_netlist(
                        on_multi_connect="ignore", instance_namer=legacy_namer
                    )
                    or {}
                )
                netlist_diff = _compare_netlist_dicts(
                    up_nl,
                    got_nl,
                    ref_path="gdsfactory9 (live get_netlist)",
                )
            elif netlist_diff.get("status") == "no_ref":
                netlist_diff = {
                    "status": "no_ref",
                    "has_ref": False,
                    "ref_path": None,
                    "reason": "gdsfactory9 component.get_netlist() raised / returned None",
                }
        except Exception as err:
            return {
                "cell": cell_name,
                "source": chosen,
                "available_sources": [
                    s for s, ok in (("ref", has_ref), ("upstream", has_up)) if ok
                ],
                "error": f"gdsfactory9 oracle failed: {type(err).__name__}: {err}",
                "images": {"ours": f"/api/cache/{chosen}/{cell_name}/ours.png"},
                "netlist": netlist_diff,
            }

    gf.plot(
        str(actual_ref_gds),
        out=str(ref_png),
        width=640,
        height=480,
        theme="dark",
        show=False,
    )

    diff_res = diff(str(actual_ref_gds), str(ours_gds))
    old_comp = read_top_cell(str(actual_ref_gds))
    new_comp = read_top_cell(str(ours_gds))
    metrics = xor_metrics(old_comp, new_comp)
    label_diff = _compare_labels(old_comp, new_comp)

    images: dict[str, str | None] = {
        "ours": f"/api/cache/{chosen}/{cell_name}/ours.png",
        "ref": f"/api/cache/{chosen}/{cell_name}/ref.png",
        "xor": None,
    }
    if diff_res.has_differences and diff_res.layers:
        xor_comp = _xor_region(old_comp, new_comp, cell_name)
        gf.write_gds([xor_comp], str(xor_gds))
        gf.plot(
            str(xor_gds),
            out=str(xor_png),
            width=640,
            height=480,
            theme="dark",
            show=False,
        )
        images["xor"] = f"/api/cache/{chosen}/{cell_name}/xor.png"

    layers = [
        {
            "layer": f"{l.layer[0]}/{l.layer[1]}",
            "ref_area": round(float(l.ref_area), 6),
            "run_area": round(float(l.run_area), 6),
            "xor_area": round(float(l.xor_area), 6),
            "iou": round(float(l.iou), 6),
            "polygon_count_ref": int(l.polygon_count_ref),
            "polygon_count_run": int(l.polygon_count_run),
            "present_in": str(l.present_in),
        }
        for l in diff_res.layers
    ]

    result: _Inspection = {
        "cell": cell_name,
        "source": chosen,
        "ref_label": ref_label,
        "available_sources": [
            s for s, ok in (("ref", has_ref), ("upstream", has_up)) if ok
        ],
        "has_differences": bool(diff_res.has_differences),
        "metrics": {
            "xor_area": round(float(metrics.get("xor_area", 0.0)), 6) + 0.0,
            "union_area": round(float(metrics.get("union_area", 0.0)), 6) + 0.0,
            "iou": round(float(metrics.get("iou", 1.0)), 6) + 0.0,
            "xor_polygons": int(metrics.get("xor_polygons", 0)),
        },
        "layers": layers,
        "labels": label_diff,
        "ports": port_diff,
        "netlist": netlist_diff,
        "images": images,
        "cached": False,
    }
    meta_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _display_path(path: Path, root: Path = ROOT) -> str:
    """`path` relative to `root` when it lies inside it, else as given."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _status_url(root: Path = ROOT) -> str | None:
    """The public `/status/` page, from `site_url` in `zensical.toml`."""
    try:
        site = tomllib.loads((root / "zensical.toml").read_text(encoding="utf-8"))[
            "project"
        ]["site_url"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return None
    return site.rstrip("/") + "/status/"


def _git_short_rev(root: Path = ROOT) -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return done.stdout.strip() or None if done.returncode == 0 else None
    except Exception:
        return None


def _export_cell_worker(job: _Job) -> tuple[str, _Comparison]:
    """Top-level worker: diff GDS, render PNGs, and write per-cell static JSON."""
    import gdsfactory as gf
    from gdsfactory.difftest import _xor_region, diff, read_top_cell, xor_metrics

    name = job["name"]
    ours_gds = job["ours_gds"]
    ref_gds = job["ref_gds"]
    ref_label = job["ref_label"]
    source = job["source"]
    available_sources = job["available_sources"]
    netlist_diff = job["netlist"]
    port_diff = job["ports"]
    img_dir = Path(job["img_dir"])
    cell_json = Path(job["cell_json"])
    no_ref_reason = job.get("no_ref_reason")

    img_dir.mkdir(parents=True, exist_ok=True)
    ours_png = img_dir / "ours.png"
    ref_png = img_dir / "ref.png"
    xor_png = img_dir / "xor.png"

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        try:
            gf.plot(
                ours_gds,
                out=str(ours_png),
                width=640,
                height=480,
                theme="dark",
                show=False,
            )
        except Exception as err:
            err_msg = f"plot failed: {type(err).__name__}: {err}"
            payload = {
                "cell": name,
                "source": source,
                "ref_label": ref_label,
                "available_sources": available_sources,
                "error": err_msg,
                "netlist": netlist_diff,
                "cached": False,
            }
            cell_json.write_text(json.dumps(payload), encoding="utf-8")
            return name, {"status": "error", "reason": err_msg}

        if not ref_gds:
            reason = no_ref_reason or "no reference GDS"
            payload = {
                "cell": name,
                "source": source,
                "ref_label": ref_label,
                "available_sources": available_sources,
                "error": reason,
                "images": {
                    "ours": f"data/img/{name}/ours.png",
                    "ref": None,
                    "xor": None,
                },
                "netlist": netlist_diff,
                "ports": port_diff,
                "cached": False,
            }
            cell_json.write_text(json.dumps(payload), encoding="utf-8")
            return name, {"status": "no_ref", "reason": reason}

        try:
            diff_res = diff(ref_gds, ours_gds)
            old_comp = read_top_cell(ref_gds)
            new_comp = read_top_cell(ours_gds)
            metrics = xor_metrics(old_comp, new_comp)
            label_diff = _compare_labels(old_comp, new_comp)
        except Exception as err:
            err_msg = f"{type(err).__name__}: {err}"
            payload = {
                "cell": name,
                "source": source,
                "ref_label": ref_label,
                "available_sources": available_sources,
                "error": err_msg,
                "images": {
                    "ours": f"data/img/{name}/ours.png",
                    "ref": None,
                    "xor": None,
                },
                "netlist": netlist_diff,
                "ports": port_diff,
                "cached": False,
            }
            cell_json.write_text(json.dumps(payload), encoding="utf-8")
            return name, {"status": "error", "reason": err_msg}

        images: dict[str, str | None] = {
            "ours": f"data/img/{name}/ours.png",
            # Identical layouts render identically under deterministic layer order,
            # so reuse `ours.png` when there are no differences to halve site size.
            "ref": f"data/img/{name}/ours.png",
            "xor": None,
        }
        if diff_res.has_differences:
            gf.plot(
                ref_gds,
                out=str(ref_png),
                width=640,
                height=480,
                theme="dark",
                show=False,
            )
            images["ref"] = f"data/img/{name}/ref.png"
            if diff_res.layers:
                xor_comp = _xor_region(old_comp, new_comp, name)
                xor_gds = str(Path(ours_gds).with_suffix(".xor.gds"))
                gf.write_gds([xor_comp], xor_gds)
                gf.plot(
                    xor_gds,
                    out=str(xor_png),
                    width=640,
                    height=480,
                    theme="dark",
                    show=False,
                )
                images["xor"] = f"data/img/{name}/xor.png"

        layers = [
            {
                "layer": f"{l.layer[0]}/{l.layer[1]}",
                "ref_area": round(float(l.ref_area), 6),
                "run_area": round(float(l.run_area), 6),
                "xor_area": round(float(l.xor_area), 6),
                "iou": round(float(l.iou), 6),
                "polygon_count_ref": int(l.polygon_count_ref),
                "polygon_count_run": int(l.polygon_count_run),
                "present_in": str(l.present_in),
            }
            for l in diff_res.layers
        ]

        payload = {
            "cell": name,
            "source": source,
            "ref_label": ref_label,
            "available_sources": available_sources,
            "has_differences": bool(diff_res.has_differences),
            "metrics": {
                "xor_area": round(float(metrics.get("xor_area", 0.0)), 6) + 0.0,
                "union_area": round(float(metrics.get("union_area", 0.0)), 6) + 0.0,
                "iou": round(float(metrics.get("iou", 1.0)), 6) + 0.0,
                "xor_polygons": int(metrics.get("xor_polygons", 0)),
            },
            "layers": layers,
            "labels": label_diff,
            "ports": port_diff,
            "netlist": netlist_diff,
            "images": images,
            "cached": False,
        }
        cell_json.write_text(json.dumps(payload), encoding="utf-8")

        if diff_res.has_differences:
            total_xor = sum(layer.xor_area for layer in diff_res.layers)
            return name, {
                "status": "differs",
                "xor_area": total_xor,
                "reason": _format_gds_diff_reason(diff_res, label_diff),
            }
        return name, {
            "status": "same",
            "xor_area": 0.0,
            "reason": "identical to reference GDS",
        }


def export_static(
    out_dir: Path,
    *,
    root: Path = ROOT,
    parity_log: Path | None = None,
    include_recorded: bool = False,
    cell_names: list[str] | None = None,
) -> _Report:
    """Export a self-contained, read-only static triage dashboard to `out_dir`."""
    import gdsfactory as gf
    from gdsfactory.get_netlist import legacy_namer

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    data_dir = out_dir / "data"
    cells_dir = data_dir / "cells"
    imgs_dir = data_dir / "img"
    cells_dir.mkdir(parents=True, exist_ok=True)
    imgs_dir.mkdir(parents=True, exist_ok=True)

    gds_dir = root / "vendor/gdsfactory-test-data/gds"
    nl_dir = root / "tests/test-data-regression"
    div_path = root / "divergences.toml"
    accepted = divmod.load(div_path) if div_path.exists() else {}

    if cell_names is None:
        all_cells = sorted(set(list_library_cells()) | set(accepted))
        include_all = True
    else:
        all_cells = sorted(set(cell_names))
        include_all = False

    has_up = upstream_available()
    gds_results: dict[str, _Comparison] = {}
    nl_results: dict[str, _Comparison] = {}
    built_ours_gds: dict[str, str] = {}
    built_ours_nl: dict[str, _Netlist] = {}
    built_ours_ports: dict[str, dict[str, _Port]] = {}
    need_up_gds: set[str] = set()
    need_up_nl: set[str] = set()

    with tempfile.TemporaryDirectory(prefix="gdsf-triage-export-") as tmp:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name in all_cells:
                ref_gds = gds_dir / f"{name}.gds"
                ref_nl = nl_dir / f"test_netlists_{name}_.yml"
                try:
                    comp = build_cell(name)
                except Exception as err:
                    err_msg = f"{type(err).__name__}: {err}"
                    gds_results[name] = {"status": "error", "reason": err_msg}
                    nl_results[name] = {"status": "error", "reason": err_msg}
                    (cells_dir / f"{name}.json").write_text(
                        json.dumps(
                            {
                                "cell": name,
                                "source": "ref",
                                "error": f"gdsfactory10 build failed: {err_msg}",
                                "netlist": {
                                    "status": "error",
                                    "has_ref": False,
                                    "reason": err_msg,
                                },
                            }
                        ),
                        encoding="utf-8",
                    )
                    continue

                out_gds = os.path.join(tmp, f"{name}.gds")
                gf.write_gds([comp], out_gds)
                built_ours_gds[name] = out_gds
                built_ours_ports[name] = _serialize_ports(
                    list(comp.ports), is_ours=True
                )
                if not ref_gds.exists():
                    need_up_gds.add(name)

                if ref_nl.exists():
                    nl_results[name] = compare_netlist(
                        name, root=root, ref_dir=nl_dir, comp=comp
                    )
                else:
                    need_up_nl.add(name)
                    try:
                        built_ours_nl[name] = (
                            comp.get_netlist(
                                on_multi_connect="ignore", instance_namer=legacy_namer
                            )
                            or {}
                        )
                    except Exception as err:
                        nl_results[name] = {
                            "status": "error",
                            "reason": f"{type(err).__name__}: {err}",
                        }
                        need_up_nl.discard(name)

        up_batch = fetch_upstream_fallback(
            need_up_gds,
            need_up_nl,
            out_dir=Path(tmp) / "upstream_ref",
            root=root,
        )

        for name in sorted(need_up_nl):
            up_entry = up_batch.get(name)
            if up_entry is None:
                nl_results[name] = {
                    "status": "no_ref",
                    "has_ref": False,
                    "ref_path": None,
                    "reason": "no recorded reference netlist",
                }
            elif up_entry.get("status") != "ok":
                nl_results[name] = {
                    "status": "no_ref",
                    "has_ref": False,
                    "ref_path": None,
                    "reason": up_entry.get("reason", "no gdsfactory9 netlist"),
                }
            elif isinstance(up_entry.get("netlist"), dict):
                nl_results[name] = _compare_netlist_dicts(
                    up_entry["netlist"],
                    built_ours_nl[name],
                    ref_path="gdsfactory9 (live get_netlist)",
                )
            else:
                nl_results[name] = {
                    "status": "no_ref",
                    "has_ref": False,
                    "ref_path": None,
                    "reason": up_entry.get(
                        "netlist_error", "gdsfactory9 component.get_netlist() failed"
                    ),
                }

        jobs: list[_Job] = []
        for name, ours_gds in sorted(built_ours_gds.items()):
            ref_gds = gds_dir / f"{name}.gds"
            has_ref = ref_gds.exists()
            up_entry = up_batch.get(name)
            chosen_ref: str | None = str(ref_gds) if has_ref else None
            ref_label = "Reference GDS"
            source = "ref"
            no_ref_reason = None
            if not has_ref:
                if up_entry and up_entry.get("status") == "ok" and up_entry.get("gds"):
                    chosen_ref = str(up_entry["gds"])
                    ref_label = "gdsfactory9"
                    source = "upstream"
                else:
                    no_ref_reason = (
                        up_entry.get("reason") or up_entry.get("gds_error")
                        if up_entry
                        else "no committed reference GDS"
                    )

            jobs.append(
                {
                    "name": name,
                    "ours_gds": ours_gds,
                    "ref_gds": chosen_ref,
                    "ref_label": ref_label,
                    "source": source,
                    "available_sources": [
                        s for s, ok in (("ref", has_ref), ("upstream", has_up)) if ok
                    ],
                    "netlist": nl_results.get(name),
                    "ports": None,
                    "img_dir": str(imgs_dir / name),
                    "cell_json": str(cells_dir / f"{name}.json"),
                    "no_ref_reason": no_ref_reason,
                }
            )

        if len(jobs) > 4:
            with _comparison_pool() as ex:
                for name, res in ex.map(_export_cell_worker, jobs, chunksize=8):
                    gds_results[name] = res
        else:
            for job in jobs:
                name, res = _export_cell_worker(job)
                gds_results[name] = res

    state = collect(
        root=root,
        parity_log=parity_log,
        live_gds=False,
        include_all_cells=include_all,
        include_recorded=include_recorded,
        cached_live=(gds_results, nl_results),
        only_cells=set(all_cells) if cell_names is not None else None,
    )
    state["sources"]["commit"] = _git_short_rev(root)
    state["sources"]["static_export"] = True
    (data_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")

    html = UI_HTML.read_text(encoding="utf-8")
    static_boot = "<script>window.TRIAGE_STATIC = true;</script>\n<script>"
    assert "<script>" in html, "triage_ui.html missing <script> tag"
    (out_dir / "index.html").write_text(
        html.replace("<script>", static_boot, 1),
        encoding="utf-8",
    )
    return state


# ---------------------------------------------------------------------------
# Mutations: divergences.toml & model divergence pages
# ---------------------------------------------------------------------------


def upsert_divergence(
    cell_name: str,
    payload: Mapping[str, object],
    *,
    root: Path = ROOT,
) -> list[str]:
    if not SAFE_NAME_RE.match(cell_name):
        raise ValueError(f"invalid cell name: {cell_name!r}")
    div_path = root / "divergences.toml"
    cells = divmod.load(div_path) if div_path.exists() else {}
    checks = payload.get("checks", [])
    if not isinstance(checks, (list, tuple)) or not all(
        isinstance(check, str) for check in checks
    ):
        raise ValueError("checks must be a list of strings")
    entry: dict[str, object] = {
        "kind": str(payload.get("kind", "")).strip(),
        "checks": list(checks),
        "reason": str(payload.get("reason", "")).strip(),
    }
    page_slug = str(payload.get("page") or "").strip()
    if page_slug:
        if not SAFE_SLUG_RE.match(page_slug):
            raise ValueError(f"invalid page slug: {page_slug!r}")
        entry["page"] = page_slug
    cells[cell_name] = entry
    return divmod.save_and_sync(cells, root=root)


def delete_divergence(cell_name: str, *, root: Path = ROOT) -> list[str]:
    if not SAFE_NAME_RE.match(cell_name):
        raise ValueError(f"invalid cell name: {cell_name!r}")
    div_path = root / "divergences.toml"
    cells = divmod.load(div_path) if div_path.exists() else {}
    if cell_name not in cells:
        return []
    del cells[cell_name]
    return divmod.save_and_sync(cells, root=root)


def create_model_page(payload: Mapping[str, object], *, root: Path = ROOT) -> list[str]:
    slug = str(payload.get("slug", "")).strip().lower()
    title = str(payload.get("title", "")).strip()
    summary = str(payload.get("summary", "")).strip()
    gdsfactory_text = (
        str(payload.get("gdsfactory", "")).strip()
        or "Describe gdsfactory9's behaviour."
    )
    gdsf_text = (
        str(payload.get("gdsf", "")).strip() or "Describe gdsfactory10's behaviour."
    )
    why_text = (
        str(payload.get("why", "")).strip()
        or "Explain why gdsfactory10 differs by design."
    )
    impact_text = (
        str(payload.get("impact", "")).strip() or "Explain what a port should do."
    )

    if not SAFE_SLUG_RE.fullmatch(slug) or slug in {"index", "cells"}:
        raise ValueError(
            f"invalid slug {slug!r} (use lowercase letters, digits, hyphens)"
        )
    if not title or not summary:
        raise ValueError("title and summary are required")

    docs_dir = root / "docs/migration/divergences"
    docs_dir.mkdir(parents=True, exist_ok=True)
    base = os.path.realpath(docs_dir)
    page_path = os.path.normpath(os.path.join(base, f"{slug}.md"))
    if not page_path.startswith(base + os.sep):
        raise ValueError("page must stay inside the divergences directory")

    body = "\n".join(
        [
            f"# {title}",
            "",
            '!!! abstract "In one line"',
            f"    {summary}",
            "",
            "## gdsfactory9",
            "",
            gdsfactory_text,
            "",
            "## gdsfactory10",
            "",
            gdsf_text,
            "",
            "## Why",
            "",
            why_text,
            "",
            "## Porting impact",
            "",
            impact_text,
            "",
        ]
    )
    # Windows exclusive creation can follow a dangling symlink. Reject
    # existing directory entries (including broken links) on every platform
    # and retain exclusive creation to prevent overwriting concurrent files.
    if os.path.lexists(page_path):
        raise ValueError(f"page {slug}.md already exists")
    try:
        with open(page_path, "x", encoding="utf-8") as page:
            page.write(body)
    except FileExistsError as err:
        raise ValueError(f"page {slug}.md already exists") from err
    changed = [f"docs/migration/divergences/{slug}.md"]

    # Insert into `docs/migration/divergences/index.md` table if present.
    index_path = docs_dir / "index.md"
    if index_path.exists():
        index_text = index_path.read_text(encoding="utf-8")
        row = f"| [{title}]({slug}.md) | {summary} |"
        lines = index_text.splitlines()
        insert_at = None
        in_table = False
        for idx, line in enumerate(lines):
            if line.startswith("| divergence |"):
                in_table = True
            elif in_table and line.startswith("|"):
                insert_at = idx + 1
            elif in_table and not line.startswith("|"):
                break
        if insert_at is not None and f"({slug}.md)" not in index_text:
            lines.insert(insert_at, row)
            index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            changed.append("docs/migration/divergences/index.md")

    return changed


def git_diff_summary(root: Path = ROOT) -> dict[str, str]:
    status = subprocess.run(
        ["git", "status", "--short"], cwd=root, capture_output=True, text=True
    )
    diff = subprocess.run(
        [
            "git",
            "diff",
            "--",
            "divergences.toml",
            "docs/migration/divergences",
            "tests/components",
            "python/gdsfactory",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    return {
        "status": status.stdout,
        "diff": diff.stdout,
    }


# ---------------------------------------------------------------------------
# Local HTTP server
# ---------------------------------------------------------------------------


class TriageApp:
    """In-memory state + thread-safe mutation handler for the local web app."""

    def __init__(
        self,
        *,
        root: Path = ROOT,
        parity_log: Path | None = None,
        cache_dir: Path | None = None,
        out_path: Path | None = None,
        live_gds: bool = False,
        include_all_cells: bool | None = None,
        include_recorded: bool | None = None,
    ) -> None:
        self.root = root
        self.parity_log = parity_log
        self.cache_dir = (
            cache_dir if cache_dir is not None else root / "target/triage/cache"
        )
        self.out_path = (
            out_path if out_path is not None else root / "target/triage.json"
        )
        self.include_all_cells = (
            root.resolve() == ROOT.resolve()
            if include_all_cells is None
            else include_all_cells
        )
        self.include_recorded = (
            (not self.include_all_cells)
            if include_recorded is None
            else include_recorded
        )
        self.lock = threading.Lock()
        self._cached_live: (
            tuple[dict[str, _Comparison], dict[str, _Comparison]] | None
        ) = None
        self._cached_parity: dict[str, _ParityRun] = {}
        self.state = self.rescan(live_gds=live_gds)

    def record_parity(self, cell_name: str, result: _ParityRun) -> _Report:
        with self.lock:
            self._cached_parity[cell_name] = result
        return self.rescan(live_gds=False, reuse_live=True)

    def rescan(self, *, live_gds: bool = False, reuse_live: bool = False) -> _Report:
        with self.lock:
            if live_gds:
                if self.include_all_cells:
                    all_cells = sorted(
                        set(list_library_cells())
                        | set(
                            divmod.load(self.root / "divergences.toml")
                            if (self.root / "divergences.toml").exists()
                            else {}
                        )
                    )
                    self._cached_live = check_all_live(
                        all_cells,
                        root=self.root,
                        ref_gds_dir=self.root / "vendor/gdsfactory-test-data/gds",
                        ref_netlist_dir=self.root / "tests/test-data-regression",
                    )
                    cached = self._cached_live
                    run_live = False
                else:
                    self._cached_live = None
                    cached = None
                    run_live = True
            elif reuse_live and self._cached_live is not None:
                cached = self._cached_live
                run_live = False
            else:
                cached = None
                run_live = False

            self.state = collect(
                root=self.root,
                parity_log=self.parity_log,
                live_gds=run_live,
                include_all_cells=self.include_all_cells,
                include_recorded=self.include_recorded,
                cached_live=cached,
                cached_parity=dict(self._cached_parity),
            )
            _mkdir_p(self.out_path.parent)
            self.out_path.write_text(
                json.dumps(self.state, indent=2) + "\n", encoding="utf-8"
            )
            return self.state


def make_handler(app: TriageApp) -> type[http.server.BaseHTTPRequestHandler]:
    # Only names exported by the library can select files in the visual cache
    # and the GDS and netlist reference directories.
    library_cells = {name: name for name in list_library_cells()}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(
            self, format: str, *args: object
        ) -> None:  # quiet unless errors
            pass

        def _send_json(self, code: int, payload: object) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, object]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON object expected")
            return parsed

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in {"/", "/index.html"}:
                html = UI_HTML.read_bytes()
                self._send_bytes(200, "text/html; charset=utf-8", html)
                return

            if path == "/api/state":
                self._send_json(200, app.state)
                return

            if path == "/api/git-diff":
                self._send_json(200, git_diff_summary(app.root))
                return

            m_vis = re.fullmatch(r"/api/cell/([A-Za-z0-9_]+)/visual", path)
            if m_vis:
                cell = library_cells.get(m_vis.group(1))
                if cell is None:
                    self._send_json(404, {"error": "unknown cell"})
                    return
                source = qs.get("source", ["auto"])[0]
                refresh = qs.get("refresh", ["0"])[0] in {"1", "true", "yes"}
                try:
                    result = inspect_cell(
                        cell,
                        source=source,
                        refresh=refresh,
                        root=app.root,
                        cache_dir=app.cache_dir,
                    )
                    if (
                        source == "upstream"
                        and upstream_available()
                        and not app.state["sources"].get("upstream_available")
                    ):
                        with app.lock:
                            app.state["sources"]["upstream_available"] = True
                            for item in app.state["cells"]:
                                item["upstream_available"] = True
                    result["upstream_available"] = bool(
                        app.state["sources"].get("upstream_available")
                    )
                    self._send_json(200, result)
                except Exception as err:
                    self._send_json(500, {"error": f"{type(err).__name__}: {err}"})
                return

            m_nl = re.fullmatch(r"/api/cell/([A-Za-z0-9_]+)/netlist", path)
            if m_nl:
                cell = library_cells.get(m_nl.group(1))
                if cell is None:
                    self._send_json(404, {"error": "unknown cell"})
                    return
                try:
                    result = compare_netlist(cell, root=app.root)
                    self._send_json(200, result)
                except Exception as err:
                    self._send_json(500, {"error": f"{type(err).__name__}: {err}"})
                return

            m_cache = re.fullmatch(
                r"/api/cache/(ref|upstream)/([A-Za-z0-9_]+)/(ours|ref|xor)\.png", path
            )
            if m_cache:
                src, name, kind = m_cache.groups()
                cell = library_cells.get(name)
                if cell is None:
                    self._send_json(404, {"error": "unknown cell"})
                    return
                img = app.cache_dir / src / cell / f"{kind}.png"
                if img.exists():
                    self._send_bytes(200, "image/png", img.read_bytes())
                else:
                    self._send_json(404, {"error": "image not found"})
                return

            self._send_json(404, {"error": f"not found: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                payload = self._read_json()
            except Exception as err:
                self._send_json(400, {"error": f"invalid JSON: {err}"})
                return

            if path == "/api/scan":
                live = bool(payload.get("live", False))
                state = app.rescan(live_gds=live)
                self._send_json(200, {"state": state})
                return

            m_parity = re.fullmatch(r"/api/cell/([A-Za-z0-9_]+)/parity", path)
            if m_parity:
                cell = m_parity.group(1)
                try:
                    count = payload.get("examples", 100)
                    seed_raw = payload.get("seed")
                    if not isinstance(count, (int, str)) or (
                        seed_raw is not None and not isinstance(seed_raw, (int, str))
                    ):
                        raise ValueError("examples and seed must be integers")
                    examples = int(count)
                    seed = int(seed_raw) if seed_raw not in (None, "") else None
                    result = run_cell_parity(
                        cell,
                        examples=examples,
                        seed=seed,
                        root=app.root,
                    )
                    state = app.record_parity(cell, result)
                    self._send_json(200, {"result": result, "state": state})
                except ValueError as err:
                    self._send_json(400, {"error": str(err)})
                except Exception as err:
                    self._send_json(500, {"error": f"{type(err).__name__}: {err}"})
                return

            m_div = re.fullmatch(r"/api/divergences/([A-Za-z0-9_]+)", path)
            if m_div:
                cell = m_div.group(1)
                try:
                    with app.lock:
                        changed = upsert_divergence(cell, payload, root=app.root)
                    state = app.rescan(live_gds=False, reuse_live=True)
                    self._send_json(200, {"changed": changed, "state": state})
                except ValueError as err:
                    self._send_json(400, {"error": str(err)})
                except Exception as err:
                    self._send_json(500, {"error": f"{type(err).__name__}: {err}"})
                return

            if path == "/api/run-example":
                try:
                    source = str(payload.get("source", ""))
                    result = run_example_code(source)
                    self._send_json(200, result)
                except ValueError as err:
                    self._send_json(400, {"error": str(err)})
                except Exception as err:
                    self._send_json(500, {"error": f"{type(err).__name__}: {err}"})
                return

            if path == "/api/mirrors":
                try:
                    with app.lock:
                        changed = update_mirrors_decorator(payload, root=app.root)
                    state = app.rescan(live_gds=False, reuse_live=True)
                    self._send_json(200, {"changed": changed, "state": state})
                except ValueError as err:
                    self._send_json(400, {"error": str(err)})
                except Exception as err:
                    self._send_json(500, {"error": f"{type(err).__name__}: {err}"})
                return

            if path == "/api/model-pages":
                try:
                    with app.lock:
                        changed = create_model_page(payload, root=app.root)
                    state = app.rescan(live_gds=False, reuse_live=True)
                    self._send_json(200, {"changed": changed, "state": state})
                except ValueError as err:
                    self._send_json(400, {"error": str(err)})
                except Exception as err:
                    self._send_json(500, {"error": f"{type(err).__name__}: {err}"})
                return

            self._send_json(404, {"error": f"not found: {path}"})

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            m_div = re.fullmatch(r"/api/divergences/([A-Za-z0-9_]+)", parsed.path)
            if m_div:
                cell = m_div.group(1)
                try:
                    with app.lock:
                        changed = delete_divergence(cell, root=app.root)
                    state = app.rescan(live_gds=False, reuse_live=True)
                    self._send_json(200, {"changed": changed, "state": state})
                except ValueError as err:
                    self._send_json(400, {"error": str(err)})
                except Exception as err:
                    self._send_json(500, {"error": f"{type(err).__name__}: {err}"})
                return
            self._send_json(404, {"error": f"not found: {parsed.path}"})

    return Handler


def start_server(
    app: TriageApp, *, host: str = "127.0.0.1", port: int = 8787
) -> http.server.ThreadingHTTPServer:
    return http.server.ThreadingHTTPServer((host, port), make_handler(app))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Parity triage collector and local web UI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser(
        "scan", help="Collect divergences, errors and review items into JSON."
    )
    p_scan.add_argument(
        "--live",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run live Rust GDS and netlist diffs on all cells (default: on; use --no-live to skip).",
    )
    p_scan.add_argument(
        "--with-recorded",
        action="store_true",
        default=False,
        help="Also overlay the recorded LEDGER.md failures and treat checks that did not run as passed.",
    )
    p_scan.add_argument(
        "--parity-log",
        type=Path,
        default=None,
        help="Parity sweep log that fills the parity check (default: target/parity.log, if present).",
    )
    p_scan.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p_scan.add_argument(
        "--json", action="store_true", dest="to_stdout", help="Print JSON to stdout."
    )

    p_serve = sub.add_parser(
        "serve", help="Run the interactive local parity triage web app."
    )
    p_serve.add_argument(
        "port_pos", nargs="?", type=int, help="Optional port (default: 8787)."
    )
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument(
        "--live",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run live GDS and netlist checks on all cells on startup (default: on; use --no-live to skip).",
    )
    p_serve.add_argument(
        "--with-recorded",
        action="store_true",
        default=False,
        help="Also overlay the recorded LEDGER.md failures and treat checks that did not run as passed.",
    )
    p_serve.add_argument(
        "--parity-log",
        type=Path,
        default=None,
        help="Parity sweep log that fills the parity check (default: target/parity.log, if present).",
    )
    p_serve.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open a browser tab automatically.",
    )

    p_export = sub.add_parser(
        "export",
        help="Export a read-only static triage dashboard (for docs /status/).",
    )
    p_export.add_argument("--out", type=Path, default=ROOT / "status-site")
    p_export.add_argument(
        "--with-recorded",
        action="store_true",
        default=False,
        help="Also overlay the recorded LEDGER.md failures and treat checks that did not run as passed.",
    )
    p_export.add_argument(
        "--parity-log",
        type=Path,
        default=None,
        help="Parity sweep log that fills the parity check (default: target/parity.log, if present).",
    )

    args = parser.parse_args(argv)

    if args.command == "export":
        print(f"Exporting static parity status dashboard to {args.out}...", flush=True)
        state = export_static(
            args.out,
            parity_log=args.parity_log,
            include_recorded=args.with_recorded,
        )
        s = state["summary"]
        rel = args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out
        print(
            f"triage: exported {rel} — {s['total_cells']} cells "
            f"({s['needs_decision']} needs decision, {s['stale']} stale, "
            f"{s['accepted']} accepted, {s['decomp']} decomp, "
            f"{s['no_ref']} no ref, {s['ok']} ok; {s['api_review']} API review)"
        )
        return 0

    if args.command == "scan":
        if args.live and not args.to_stdout:
            print("Scanning all cells (GDS + netlist)...", flush=True)
        report = collect(
            parity_log=args.parity_log,
            live_gds=args.live,
            include_recorded=args.with_recorded,
        )
        if args.to_stdout:
            print(json.dumps(report, indent=2))
        else:
            _mkdir_p(args.out.parent)
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            s = report["summary"]
            rel = (
                args.out.relative_to(ROOT)
                if args.out.is_relative_to(ROOT)
                else args.out
            )
            print(
                f"triage: wrote {rel} — {s['total_cells']} cells "
                f"({s['needs_decision']} needs decision, {s['stale']} stale, "
                f"{s['accepted']} accepted, {s['decomp']} decomp, "
                f"{s['no_ref']} no ref, {s['ok']} ok; "
                f"{s['other_failures']} other test failure(s), {s['api_review']} API review)"
            )
        return 0

    port = (
        args.port
        if args.port is not None
        else (args.port_pos if args.port_pos is not None else 8787)
    )
    if args.live:
        print("Scanning all cells (GDS + netlist)...", flush=True)
    app = TriageApp(
        parity_log=args.parity_log,
        live_gds=args.live,
        include_recorded=args.with_recorded,
    )
    server = start_server(app, port=port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    s = app.state["summary"]
    print(
        f"Parity triage: {url} — {s['total_cells']} cells "
        f"({s['needs_decision']} needs decision, {s['stale']} stale, "
        f"{s['accepted']} accepted, {s['decomp']} decomp, "
        f"{s['no_ref']} no ref, {s['ok']} ok; "
        f"{s['other_failures']} other failures, {s['api_review']} API review)"
    )
    if not args.no_open:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
