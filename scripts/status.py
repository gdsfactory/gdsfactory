#!/usr/bin/env python3
"""Write the "Parity status" page, `docs/status.md`.

One table answers "how close is GDSFactory to gdsfactory, and is it moving":
one row per metric, its value now, its change over the last week, and the one
source that holds it. Each metric then gets a short section with the detail
and a link to that source. Nothing here is a source itself; every number is
read from the source the table names:

| metric | source |
|---|---|
| API surface | `mirror.toml` |
| model divergences | `docs/migration/divergences/*.md` |
| per-cell divergences | `divergences.toml` |
| cell builds, timings | the benchmark's CI records (`--records`, default `benchmarks/`) |
| ported tests | `ported/tests/LEDGER.md` |

The page is static Markdown: no JavaScript, no curation. A missing source
(no benchmark records in a dev checkout) shows as "not
recorded", never as a failure.

    python scripts/status.py [--records DIR]

Run as `just status`; `just docs-build` runs it first.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import statistics
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Set
from pathlib import Path
from typing import overload

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from gen_migration_docs import STATUS_LABELS, STATUSES, load_ledger

OUT = ROOT / "docs/status.md"
REPO = "https://github.com/gdsfactory/gdsfactory"
BLOB = f"{REPO}/blob/main"
WEEK = datetime.timedelta(days=7)
NOT_RECORDED = "not recorded"


def git_show(rev: str | None, path: str) -> str | None:
    """`path` as it was at `rev`, or None when there is no such revision or file."""
    if rev is None:
        return None
    done = subprocess.run(
        ["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True
    )
    return done.stdout if done.returncode == 0 else None


def week_ago_rev() -> str | None:
    done = subprocess.run(
        ["git", "rev-list", "-1", "--before=7 days ago", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip() or None


def delta(
    now: float | None, then: float | None, *, unit: str = "", better: str = "up"
) -> str:
    """`+3`, `-1.2x`, or `=`, with an arrow when it is a change for the better/worse."""
    if now is None or then is None:
        return "–"
    diff = now - then
    if abs(diff) < 1e-9:
        return "="
    good = (diff > 0) == (better == "up")
    sign = "+" if diff > 0 else "−"
    text = (
        f"{sign}{abs(diff):g}{unit}"
        if isinstance(diff, int)
        else f"{sign}{abs(diff):.1f}{unit}"
    )
    return f"{text} {'▲' if good else '▼'}"


# --------------------------------------------------------------------------
# API surface: mirror.toml
# --------------------------------------------------------------------------


@overload
def mirror_counts(text: str) -> dict[str, int]: ...


@overload
def mirror_counts(text: None) -> None: ...


def mirror_counts(text: str | None) -> dict[str, int] | None:
    if text is None:
        return None
    counts = {label: 0 for label, _ in STATUSES}
    for _, entry in load_ledger(text):
        label = STATUS_LABELS[str(entry["status"])]
        counts[label] = counts.get(label, 0) + 1
    return counts


def ported_share(counts: dict[str, int] | None) -> float | None:
    """Fully + semi-ported over everything that is not removed, as a percentage."""
    if not counts:
        return None
    ported = counts["Fully ported"] + counts["Semi-ported"]
    open_ = ported + counts["Pending"] + counts["Review"]
    return 100 * ported / open_ if open_ else None


# --------------------------------------------------------------------------
# Divergences
# --------------------------------------------------------------------------


def divergence_pages(exclude: Set[str] = frozenset()) -> list[tuple[str, str]]:
    """`(title, file)` of every model-divergence page (excluding per-cell pages)."""
    folder = ROOT / "docs/migration/divergences"
    skip = {"index.md", "cells.md"} | exclude
    pages = []
    for path in sorted(folder.glob("*.md")):
        if path.name in skip:
            continue
        title = path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        pages.append((title, path.name))
    return pages


@overload
def cell_divergences(text: str) -> dict[str, dict]: ...


@overload
def cell_divergences(text: None) -> None: ...


def cell_divergences(text: str | None) -> dict[str, dict] | None:
    return tomllib.loads(text)["cells"] if text is not None else None


# --------------------------------------------------------------------------
# Benchmark records
# --------------------------------------------------------------------------


def _median(values: Iterable[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def load_records(folder: Path) -> list[dict]:
    """The benchmark's records, oldest first. `latest.json` is a pointer to one
    of them, not a record, so it is skipped."""
    records = []
    for path in folder.glob("*.json"):
        if path.name == "latest.json":
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if "scenarios" in record:
            records.append(record)
    records.sort(key=lambda r: r.get("date", ""))
    return records


def record_at(records: list[dict], when: datetime.datetime) -> dict | None:
    """The newest record no newer than `when`."""
    older = [r for r in records if r.get("date", "") <= when.isoformat()]
    return older[-1] if older else None


def builds(record: dict | None) -> dict[str, int] | None:
    """How many cells built with their defaults (`ok`) or failed (`error`).
    An older record without a build map has none."""
    if record is None or "build" not in record:
        return None
    counts: dict[str, int] = {}
    for entry in record["build"].values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    return counts


def timings(record: dict | None) -> list[tuple[str, float | None]]:
    """`(scenario, ms)` for a record's headline scenarios, on its first storage.
    Only the SDK's own timings: an older record's gdsfactory9 entries are ignored."""
    if record is None:
        return []
    scenarios = record["scenarios"]
    kind = next(iter(record["storages"]))
    ours_key = f"gdsf/{kind}"
    rows = []
    warm = scenarios["import"].get(f"{ours_key}/warm")
    if warm:
        rows.append(("import, warm store", _median(warm)))
    for measure in ("cold", "hit"):
        cells = scenarios["cells"].values()
        rows.append(
            (
                f"every cell, {measure}",
                sum(_median(c[ours_key][measure]) or 0 for c in cells if ours_key in c),
            )
        )
    if ours_key in scenarios["library"]:
        rows.append(("library", _median(scenarios["library"][ours_key])))
    rerun = scenarios["rerun"]
    if ours_key in rerun:
        rows.append(("rerun", _median([s["ms"] for s in rerun[ours_key]])))
    compose = scenarios.get("compose")
    if compose and ours_key in compose:
        rows.append(
            (f"compose, {compose['references']} refs", _median(compose[ours_key]))
        )
    return rows


def library_ms(record: dict | None) -> float | None:
    for label, value in timings(record):
        if label == "library":
            return value
    return None


# --------------------------------------------------------------------------
# Ported tests: ported/tests/LEDGER.md
# --------------------------------------------------------------------------


def ledger_runs(text: str) -> list[dict]:
    """The ledger's history rows, newest first."""
    runs = []
    for line in text.splitlines():
        match = re.match(
            r"^\| (\d{4}-\d\d-\d\d) \| `([^`]+)` \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+)",
            line,
        )
        if match:
            date, commit, passed, failed, errors, import_errors, skipped = (
                match.groups()
            )
            runs.append(
                {
                    "date": date,
                    "commit": commit,
                    "passed": int(passed),
                    "failed": int(failed) + int(errors) + int(import_errors),
                    "skipped": int(skipped),
                }
            )
    return runs


def run_at(runs: list[dict], when: datetime.date) -> dict | None:
    older = [r for r in runs if r["date"] <= when.isoformat()]
    return older[0] if older else None


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------


def ms(value: float | None) -> str:
    if value is None:
        return "–"
    return f"{value:.0f} ms" if value >= 10 else f"{value:.2f} ms"


def fmt(value: float | None, unit: str = "", digits: int = 1) -> str:
    return NOT_RECORDED if value is None else f"{value:.{digits}f}{unit}"


def render(records_dir: Path, today: datetime.date) -> str:
    then_rev = week_ago_rev()
    week_ago = datetime.datetime.combine(today - WEEK, datetime.time.max)

    mirror_now = mirror_counts((ROOT / "mirror.toml").read_text(encoding="utf-8"))
    mirror_then = mirror_counts(git_show(then_rev, "mirror.toml"))

    cells_now = cell_divergences(
        (ROOT / "divergences.toml").read_text(encoding="utf-8")
    )
    cells_then = cell_divergences(git_show(then_rev, "divergences.toml"))
    cell_pages = {
        f"{entry['page']}.md" for entry in cells_now.values() if entry.get("page")
    }
    pages = divergence_pages(exclude=cell_pages)

    records = load_records(records_dir)
    latest = records[-1] if records else None
    previous = record_at(records, week_ago)
    built = builds(latest)

    runs = ledger_runs((ROOT / "ported/tests/LEDGER.md").read_text(encoding="utf-8"))
    run_now = runs[0] if runs else None
    run_then = run_at(runs, today - WEEK)

    def share(run: dict | None) -> float | None:
        if not run:
            return None
        return (
            100 * run["passed"] / (run["passed"] + run["failed"])
            if run["passed"] + run["failed"]
            else None
        )

    rows = [
        (
            "[API surface ported](#api-surface)",
            fmt(ported_share(mirror_now), "%"),
            delta(ported_share(mirror_now), ported_share(mirror_then), unit=" pt"),
            f"[`mirror.toml`]({BLOB}/mirror.toml)",
        ),
        (
            "[Library build time](#performance)",
            fmt(library_ms(latest), " ms", digits=0),
            delta(library_ms(latest), library_ms(previous), unit=" ms", better="down"),
            "benchmark records",
        ),
        (
            "[Ported tests passing](#ported-tests)",
            fmt(share(run_now), "%"),
            delta(share(run_now), share(run_then), unit=" pt"),
            f"[`ported/tests/LEDGER.md`]({BLOB}/ported/tests/LEDGER.md)",
        ),
        (
            "[Model divergences](#divergences)",
            str(len(pages)),
            "–",
            "[divergence pages](migration/divergences/index.md)",
        ),
        (
            "[Cells allowed to differ](#divergences)",
            str(len(cells_now)),
            delta(
                len(cells_now),
                len(cells_then) if cells_then is not None else None,
                better="down",
            ),
            f"[`divergences.toml`]({BLOB}/divergences.toml)",
        ),
    ]

    out = [
        "# Parity status",
        "",
        f"*Generated by `just status` on {today.isoformat()}; do not edit by hand.*",
        "",
        "How close GDSFactory is to the pinned gdsfactory, and which way it is",
        "moving. **Change** is against a week ago (▲ better, ▼ worse). Every",
        "number is read from the one source in its row; follow it for the detail.",
        "",
        "| Metric | Now | Change (7 days) | Source |",
        "|---|---:|---:|---|",
    ]
    out += [f"| {m} | {n} | {c} | {s} |" for m, n, c, s in rows]

    # API surface
    out += ["", "## API surface", ""]
    out += [
        "What of gdsfactory's public API GDSFactory has: each name's disposition in",
        f"[`mirror.toml`]({BLOB}/mirror.toml), written by `just ledger-mirror`. The",
        "share above is fully + semi-ported over everything not removed.",
        "",
        "| Disposition | Names | Change |",
        "|---|---:|---:|",
    ]
    for status, anchor in STATUSES:
        now = mirror_now.get(status, 0)
        then = mirror_then.get(status) if mirror_then else None
        better = "down" if status in {"Pending", "Review"} else "up"
        if status.startswith("Removed"):
            better = "none"
        change = (
            delta(now, then) if better == "none" else delta(now, then, better=better)
        )
        if better == "none":
            change = change.replace(" ▲", "").replace(" ▼", "")
        out.append(f"| {status} | {now} | {change} |")

    # Performance
    out += ["", "## Performance", ""]
    if latest is None:
        out.append(
            f"No benchmark records in this build ({NOT_RECORDED}). CI publishes them on every push to `main`."
        )
    else:
        out += [
            "GDSFactory's own median wall time on the CI runner, building every",
            f"library cell with its defaults. Record `{latest['revision'][:9]}` ({latest.get('date', '')[:10]}).",
            "The method and the full history are on the [benchmarks](benchmarks.md) page.",
            "",
            "| Scenario | Time |",
            "|---|---:|",
        ]
        for label, value in timings(latest):
            out.append(f"| {label} | {ms(value)} |")
        if built is not None:
            failed = sorted(
                name
                for name, entry in latest["build"].items()
                if entry["status"] != "ok"
            )
            out += [
                "",
                f"{built.get('ok', 0)} cells build with their defaults and are timed; {len(failed)} do not.",
            ]
            if failed:
                out += ["", "| Cell | Reason |", "|---|---|"]
                for name in failed:
                    reason = latest["build"][name].get("reason", "").replace("|", "\\|")
                    out.append(f"| `{name}` | {reason} |")
        recent = records[-8:]
        if len(recent) > 1:
            out += [
                "",
                "Library build time over the last records:",
                "",
                "| Record | Date | Library |",
                "|---|---|---:|",
            ]
            for record in reversed(recent):
                rev = record["revision"]
                link = (
                    f"[`{rev[:9]}`]({REPO}/commit/{rev})"
                    if re.fullmatch(r"[0-9a-f]{7,40}", rev)
                    else f"`{rev}`"
                )
                out.append(
                    f"| {link} | {record.get('date', '')[:10]} | {ms(library_ms(record))} |"
                )

    # Ported tests
    out += ["", "## Ported tests", ""]
    if run_now is None:
        out.append(NOT_RECORDED)
    else:
        out += [
            "gdsfactory's own test suite, ported to GDSFactory (`ported/tests`), as last",
            f"recorded by `just test-ledger` on {run_now['date']} (`{run_now['commit']}`).",
            "Skipped tests carry a decided or accepted-divergence reason in the ledger.",
            "",
            "| Passed | Failed | Skipped |",
            "|---:|---:|---:|",
            f"| {run_now['passed']} | {run_now['failed']} | {run_now['skipped']} |",
        ]

    # Divergences
    out += ["", "## Divergences", ""]
    out += [
        f"**{len(pages)} model divergences**, where GDSFactory behaves differently on purpose:",
        "",
    ]
    out += [f"- [{title}](migration/divergences/{name})" for title, name in pages]
    kinds: dict[str, int] = {}
    for entry in cells_now.values():
        kinds[entry["kind"]] = kinds.get(entry["kind"], 0) + 1
    out += [
        "",
        f"**{len(cells_now)} cells allowed to differ** ("
        + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1]))
        + "), listed with their reasons on the [per-cell divergences](migration/divergences/cells.md) page.",
        "",
    ]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    text = render(args.records, datetime.date.today())
    args.out.write_text(text)
    print(
        f"status: wrote {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
