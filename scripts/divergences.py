#!/usr/bin/env python3
"""Write the per-cell divergence lists from `divergences.toml`.

`divergences.toml` is the one hand-kept list of cells that may differ from
pinned gdsfactory. The ported tests do not read it at run time: this script
writes each check's set into the test file as a generated region, and writes the docs page `docs/migration/divergences/cells.md`.

    python scripts/divergences.py           # write
    python scripts/divergences.py --check   # exit 1 when anything drifted

Run as `just divergences`; `just docs-gen` runs the check.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "divergences.toml"
PAGE = ROOT / "docs/migration/divergences/cells.md"

HEADER = """# Per-cell divergences: which cells of the library may differ from pinned
# gdsfactory, in which check, and why. This file is the only hand-kept list.
#
# Edit it, then run `just divergences`: that rewrites the generated regions in
# the ported tests and the docs page `docs/migration/divergences/cells.md`.
# `just divergences --check` (run by `just docs-gen` and CI) fails when they
# drift.
#
# Model-level divergences (behaviour the SDK changes by design, for every
# cell) are not listed here: each has a page under docs/migration/divergences/.
#
# Fields:
#   kind    rounding      an XOR sliver at database-unit scale
#           labels        only GDS text labels differ; geometry is identical
#           model         the cell is drawn differently on purpose
#           netlist       same components, different recorded ports or nets
#           uncomparable  the cell cannot be compared at all
#   checks  which checks accept the divergence:
#           gds      ported test_components.py::test_gds (skipped)
#           netlist  ported test_netlists.py::test_netlists (skipped)
#           parity   ported test_upstream_parity.py (left out of the sweep)
#   reason  one line, shown in the docs page and the skip message
#   page    optional: the docs page under docs/migration/divergences/ that
#           explains the model behind it
"""

BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")

KINDS = {
    "rounding": "Rounding",
    "labels": "Labels",
    "model": "Model",
    "netlist": "Netlist",
    "uncomparable": "Uncomparable",
}
CHECKS = {"gds", "netlist", "parity"}

# check -> (test file, the Python a generated region holds)
REGIONS = {
    "gds": (
        "tests/components/test_components.py",
        "SLIVER_DIVERGENCE = frozenset(\n    {{\n{items}    }}\n)\n",
    ),
    "netlist": (
        "tests/components/test_netlists.py",
        "ACCEPTED_DIVERGENCES = frozenset(\n    {{\n{items}    }}\n)\n",
    ),
    "parity": (
        "ported/tests/components/test_upstream_parity.py",
        "_TIME_DEPENDENT = frozenset(\n    {{\n{items}    }}\n)\n",
    ),
}


def validate(cells: dict[str, dict]) -> None:
    """Validate every entry in a divergences map; raise ValueError on bad input."""
    for name, entry in cells.items():
        if not name or not isinstance(name, str):
            raise ValueError(f"divergences.toml: invalid cell name {name!r}")
        if entry.get("kind") not in KINDS:
            raise ValueError(
                f"divergences.toml: {name}: unknown kind {entry.get('kind')!r}"
            )
        checks = entry.get("checks", [])
        bad = set(checks) - CHECKS
        if bad or not checks:
            raise ValueError(
                f"divergences.toml: {name}: checks must be a non-empty subset of {sorted(CHECKS)}"
            )
        if not str(entry.get("reason", "")).strip():
            raise ValueError(f"divergences.toml: {name}: no reason")


def load(path: Path = SOURCE) -> dict[str, dict]:
    """The cells, validated: every entry has a known kind, known checks and a reason."""
    cells = tomllib.loads(path.read_text(encoding="utf-8")).get("cells", {})
    try:
        validate(cells)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    return cells


def dump(cells: dict[str, dict]) -> str:
    """Serialize `cells` back to canonical `divergences.toml` text."""
    validate(cells)
    lines: list[str] = [HEADER.rstrip()]
    for name in sorted(cells):
        entry = cells[name]
        key = name if BARE_KEY_RE.match(name) else json.dumps(name, ensure_ascii=False)
        checks = sorted(set(entry["checks"]))
        checks_lit = (
            "[" + ", ".join(json.dumps(c, ensure_ascii=False) for c in checks) + "]"
        )
        lines += [
            "",
            f"[cells.{key}]",
            f"kind = {json.dumps(entry['kind'], ensure_ascii=False)}",
            f"checks = {checks_lit}",
            f"reason = {json.dumps(entry['reason'].strip(), ensure_ascii=False)}",
        ]
        page_slug = str(entry.get("page") or "").strip()
        if page_slug:
            lines.append(f"page = {json.dumps(page_slug, ensure_ascii=False)}")
    content = "\n".join(lines) + "\n"
    # Verify emitted TOML parses back identically before writing.
    tomllib.loads(content)
    return content


def sync(
    cells: dict[str, dict], *, root: Path = ROOT, check: bool = False
) -> list[str]:
    """Sync generated test regions and `cells.md` from `cells`; return changed relpaths."""
    drifted = []
    for key, (rel, template) in REGIONS.items():
        path = root / rel
        if not path.exists():
            continue
        items = "".join(f'        "{name}",\n' for name in in_check(cells, key))
        old = path.read_text(encoding="utf-8")
        new = splice(old, key, template.format(items=items), rel)
        if new != old:
            drifted.append(rel)
            if not check:
                path.write_text(new, encoding="utf-8")
    page_path = root / PAGE.relative_to(ROOT)
    text = page(cells)
    if not page_path.exists() or page_path.read_text(encoding="utf-8") != text:
        drifted.append(PAGE.relative_to(ROOT).as_posix())
        if not check:
            page_path.parent.mkdir(parents=True, exist_ok=True)
            page_path.write_text(text, encoding="utf-8")
    return drifted


def save_and_sync(cells: dict[str, dict], *, root: Path = ROOT) -> list[str]:
    """Write `divergences.toml` and regenerate all derived test regions and docs."""
    source_path = root / SOURCE.relative_to(ROOT)
    text = dump(cells)
    changed = []
    if not source_path.exists() or source_path.read_text(encoding="utf-8") != text:
        source_path.write_text(text, encoding="utf-8")
        changed.append(SOURCE.relative_to(ROOT).as_posix())
    changed.extend(sync(cells, root=root, check=False))
    return changed


def in_check(cells: dict[str, dict], check: str) -> list[str]:
    return sorted(name for name, entry in cells.items() if check in entry["checks"])


def splice(text: str, key: str, body: str, path: str) -> str:
    begin = f"# gen:divergences:{key}:start"
    end = f"# gen:divergences:{key}:end"
    pattern = re.compile(re.escape(begin) + r".*?\n(.*?)" + re.escape(end), re.DOTALL)
    if not pattern.search(text):
        raise SystemExit(f"{path}: no `{begin}` ... `{end}` region")
    note = " (written by `just divergences` from divergences.toml; do not edit)\n"
    return pattern.sub(lambda _: begin + note + body + end, text, count=1)


def page(cells: dict[str, dict]) -> str:
    lines = [
        "# Per-cell divergences",
        "",
        "*Generated from [`divergences.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/divergences.toml) by `just divergences`; do not edit by hand.*",
        "",
        "The cells whose output may differ from gdsfactory9, and which check",
        "accepts it. Everything not listed here is held to an exact match. The",
        "behaviour that differs for *every* cell is on the [divergences](index.md) pages.",
        "",
        "| Kind | Meaning |",
        "|---|---|",
        "| Rounding | an XOR sliver at database-unit scale: gdsfactory10 snaps and rounds independently of gdsfactory9 |",
        "| Labels | only GDS text labels differ; geometry is identical |",
        "| Model | the cell is drawn differently on purpose |",
        "| Netlist | same components, different recorded ports or nets |",
        "| Uncomparable | two builds of the cell cannot be compared at all |",
        "",
        "| Cell | Kind | Accepted in | Why |",
        "|---|---|---|---|",
    ]
    for name in sorted(cells, key=lambda n: (list(KINDS).index(cells[n]["kind"]), n)):
        entry = cells[name]
        why = entry["reason"]
        if entry.get("page"):
            why += f" ([more]({entry['page']}.md))"
        checks = ", ".join(sorted(entry["checks"]))
        lines.append(f"| `{name}` | {KINDS[entry['kind']]} | {checks} | {why} |")
    counts = {kind: sum(e["kind"] == kind for e in cells.values()) for kind in KINDS}
    lines += [
        "",
        f"{len(cells)} cells: "
        + ", ".join(f"{n} {k}" for k, n in counts.items() if n)
        + ".",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    check = "--check" in argv
    cells = load()
    drifted = sync(cells, check=check)
    if check and drifted:
        print("divergences: out of date, run `just divergences`: " + ", ".join(drifted))
        return 1
    print(
        f"divergences: {len(cells)} cells, {len(drifted)} file(s) {'stale' if check else 'updated'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
