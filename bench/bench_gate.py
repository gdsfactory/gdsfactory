#!/usr/bin/env python3
"""Advisory benchmark gate for pull requests.

`bench-gate.yml` runs a cheap benchmark on the pull request, timing the
cells the newest `main` record timed (`bench.py --cells-from`), and compares
its summary rows against that baseline record, warning when one is slower by
more than `--threshold` percent. Records live in the shared S3
prefix, not in git; the workflow downloads the baseline before it runs. It is
advisory: it never fails, so a maintainer overrules a warning by merging.

    python3 bench/bench_gate.py --base /tmp/bench-baseline.json /tmp/bench-head.json

It runs no benchmark of its own and needs no build, so a caller that already
has two records (a workflow, a developer) can use it on its own.

"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

# The summary rows the gate watches, in the order it prints them: the ones the
# benchmark skill leads with.  Each reads a gdsf-on-disk median from a record.
ROWS = (
    ("import, empty", lambda s: statistics.median(s["import"]["gdsf/disk/empty"])),
    ("import, warm", lambda s: statistics.median(s["import"]["gdsf/disk/warm"])),
    ("library", lambda s: statistics.median(s["library"]["gdsf/disk"])),
    (
        "rerun",
        lambda s: statistics.median(
            [sample["ms"] for sample in s["rerun"]["gdsf/disk"]]
        ),
    ),
)


def summary(record: dict) -> dict[str, float]:
    """The gate's summary rows from a record, in ms."""
    scenarios = record["scenarios"]
    out = {label: read(scenarios) for label, read in ROWS}
    compose = scenarios.get("compose")
    if compose:
        out["compose"] = statistics.median(compose["gdsf/disk"])
    compose_rerun = scenarios.get("compose_rerun")
    if compose_rerun:
        out["compose rerun"] = statistics.median(
            [sample["ms"] for sample in compose_rerun["gdsf/disk"]]
        )
    return out


def ident(record: dict) -> str:
    return record["revision"] + ("-dirty" if record.get("dirty") else "")


def compare(base: dict, head: dict, threshold: float) -> tuple[list[str], bool]:
    """Markdown lines and whether any row warned."""
    base_rows, head_rows = summary(base), summary(head)
    lines = [
        f"### Benchmark gate: `{ident(head)}` against `{ident(base)}`",
        "",
        f"Median ms; change is new / old. A row more than {threshold:.0f}% slower warns.",
        "",
        "| measure | base | this PR | change |",
        "| --- | ---: | ---: | ---: |",
    ]
    same_machine = base.get("machine") == head.get("machine")
    warned = False
    for label, value in head_rows.items():
        old = base_rows.get(label)
        if old is None:
            continue
        change = value / old if old else float("inf")
        flag = ""
        if change > 1.0 + threshold / 100.0:
            warned = True
            flag = " :warning:"
        lines.append(f"| {label} | {old:.2f} | {value:.2f} | {change:.2f}x{flag} |")
    if not same_machine:
        lines += [
            "",
            f":information_source: the records are from different machines "
            f"(`{base.get('machine')}` and `{head.get('machine')}`); the comparison is not a timing claim.",
        ]
    return lines, warned


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        required=True,
        help="the baseline record (the newest main record from S3)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=20.0,
        help="percent slower that warns (default 20)",
    )
    parser.add_argument("head", nargs="+", help="the record(s) the pull request adds")
    args = parser.parse_args()

    base_path = Path(args.base)
    if not base_path.exists():
        print(
            f"bench-gate: {base_path} does not exist; nothing to compare",
            file=sys.stderr,
        )
        return 0
    base = json.loads(base_path.read_text(encoding="utf-8"))

    warned = False
    for head_file in args.head:
        path = Path(head_file)
        if not path.exists():
            print(f"bench-gate: {path} does not exist", file=sys.stderr)
            continue
        lines, row_warned = compare(
            base, json.loads(path.read_text(encoding="utf-8")), args.threshold
        )
        warned = warned or row_warned
        print("\n".join(lines))
        print()

    if warned:
        # An annotation is visible on the pull request; it does not fail the
        # run, so the gate is advisory.
        print(
            f"::warning::the benchmark gate saw a summary row more than {args.threshold:.0f}% slower than {base_path.name}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
