#!/usr/bin/env python3
"""Export the static historical Benchmarks dashboard (deployed under `/benchmarks/`).

Reads all benchmark JSON records from `--records` (default `benchmarks/`,
skipping `latest.json`), extracts the SDK's own timings for the headline
scenarios (`import`, `library`, `rerun`, `compose`, `compose_rerun`, plus
`cells_cold` and `cells_hit`), on disk and in RAM, and the per-cell timings and
build failures of the latest record, and writes a self-contained static site:

    <out>/index.html
    <out>/data/benchmarks.json

Only `gdsf/...` timings are read, so an older record's gdsfactory9 entries are
ignored. Run as `just benchmarks-site [records] [out]`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import statistics
import sys
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from bench import BenchmarkRecord


class _Record(TypedDict):
    revision: str
    short_rev: str
    date: str
    machine: str
    python: str
    gdsf_version: str
    storages: list[str]
    metrics: dict[str, dict[str, float | None]]
    build: dict[str, int]


class _Cell(TypedDict):
    name: str
    gdsf_cold_ms: float | None
    gdsf_hit_ms: float | None
    gdsf_ram_cold_ms: float | None
    gdsf_ram_hit_ms: float | None


class _History(TypedDict):
    generated_at: str
    scenarios: list[dict[str, str]]
    machines: list[str]
    default_machine: str
    records: list[_Record]
    latest_cells: list[_Cell]
    latest_build_errors: list[dict[str, str]]


ROOT = Path(__file__).resolve().parent.parent
UI_HTML = Path(__file__).resolve().parent / "bench_site_ui.html"

SCENARIO_META = [
    {"key": "import", "label": "Import (warm store)", "unit": "ms"},
    {"key": "library", "label": "Library (all cells)", "unit": "ms"},
    {"key": "rerun", "label": "Rerun (warm store)", "unit": "ms"},
    {"key": "compose", "label": "Compose", "unit": "ms"},
    {"key": "compose_rerun", "label": "Compose rerun", "unit": "ms"},
    {"key": "cells_cold", "label": "Every cell (cold sum)", "unit": "ms"},
    {"key": "cells_hit", "label": "Every cell (hit sum)", "unit": "ms"},
]


def _median(values: object) -> float | None:
    if not isinstance(values, list):
        return None
    nums = [float(v) for v in values if isinstance(v, (int, float))]
    return round(statistics.median(nums), 4) if nums else None


def _sample_ms_median(samples: object) -> float | None:
    if not isinstance(samples, list):
        return None
    nums = [
        float(s["ms"])
        for s in samples
        if isinstance(s, dict) and isinstance(s.get("ms"), (int, float))
    ]
    return round(statistics.median(nums), 4) if nums else None


def _references(value: int | list[float] | list[dict[str, float]] | None) -> int | None:
    return value if isinstance(value, int) else None


def _storage_keys(raw: BenchmarkRecord) -> tuple[list[str], str, str | None]:
    storages = list(raw.get("storages") or ["disk"])
    primary = "disk" if "disk" in storages else storages[0]
    ram = "ram" if "ram" in storages and primary != "ram" else None
    return storages, f"gdsf/{primary}", f"gdsf/{ram}" if ram else None


def _extract_record(raw: BenchmarkRecord, filename: str) -> _Record:
    scenarios = raw["scenarios"]
    storages, disk_key, ram_key = _storage_keys(raw)

    metrics: dict[str, dict[str, float | None]] = {}

    def put(
        key: str, disk: float | None, ram: float | None, **extra: float | None
    ) -> None:
        if disk is not None or ram is not None:
            metrics[key] = {"gdsf_ms": disk, "gdsf_ram_ms": ram, **extra}

    imp = scenarios.get("import") or {}
    put(
        "import",
        _median(imp.get(f"{disk_key}/warm") or imp.get(disk_key)),
        _median(imp.get(f"{ram_key}/warm") or imp.get(ram_key)) if ram_key else None,
    )
    lib = scenarios.get("library") or {}
    put(
        "library",
        _median(lib.get(disk_key)),
        _median(lib.get(ram_key)) if ram_key else None,
    )
    rerun = scenarios.get("rerun") or {}
    put(
        "rerun",
        _sample_ms_median(rerun.get(disk_key)),
        _sample_ms_median(rerun.get(ram_key)) if ram_key else None,
    )
    comp = scenarios.get("compose") or {}
    put(
        "compose",
        _median(comp.get(disk_key)),
        _median(comp.get(ram_key)) if ram_key else None,
        references=_references(comp.get("references")),
    )
    cr = scenarios.get("compose_rerun") or {}
    put(
        "compose_rerun",
        _sample_ms_median(cr.get(disk_key)),
        _sample_ms_median(cr.get(ram_key)) if ram_key else None,
        references=_references(cr.get("references")),
    )

    cells = scenarios.get("cells") or {}
    for measure, mkey in (("cold", "cells_cold"), ("hit", "cells_hit")):
        sums: dict[str, float | None] = {}
        for key in (disk_key, ram_key):
            if key is None:
                sums[str(key)] = None
                continue
            values = [
                _median((entry.get(key) or {}).get(measure))
                for entry in cells.values()
                if isinstance(entry, dict)
            ]
            values = [v for v in values if v is not None]
            sums[key] = round(sum(values), 3) if values else None
        put(mkey, sums[disk_key], sums[str(ram_key)])

    # Which cells built with their defaults (newer records only).
    build_counts: dict[str, int] = {}
    for entry in (raw.get("build") or {}).values():
        if isinstance(entry, dict):
            status = str(entry.get("status", "unknown"))
            build_counts[status] = build_counts.get(status, 0) + 1

    rev = str(raw.get("revision") or Path(filename).stem)
    return {
        "revision": rev,
        "short_rev": rev[:7],
        "date": str(raw.get("date", "")),
        "machine": str(raw.get("machine", "unknown")),
        "python": str(raw.get("python", "")),
        "gdsf_version": str(raw.get("gdsf_version", "")),
        "storages": storages,
        "metrics": metrics,
        "build": build_counts,
    }


def _extract_latest_cells(raw: BenchmarkRecord) -> list[_Cell]:
    scenarios = raw["scenarios"]
    _, disk_key, ram_key = _storage_keys(raw)
    cells = scenarios.get("cells") or {}
    rows: list[_Cell] = []
    for fqname, entry in sorted(cells.items()):
        if not isinstance(entry, dict):
            continue
        disk = entry.get(disk_key) or {}
        ram = (entry.get(ram_key) or {}) if ram_key else {}
        rows.append(
            {
                "name": fqname.rsplit(".", 1)[-1],
                "gdsf_cold_ms": _median(disk.get("cold")),
                "gdsf_hit_ms": _median(disk.get("hit")),
                "gdsf_ram_cold_ms": _median(ram.get("cold")),
                "gdsf_ram_hit_ms": _median(ram.get("hit")),
            }
        )
    return rows


def _extract_build_errors(raw: BenchmarkRecord) -> list[dict[str, str]]:
    """The latest record's cells that failed to build with their defaults."""
    return [
        {"name": name.rsplit(".", 1)[-1], "reason": str(entry.get("reason", ""))}
        for name, entry in sorted((raw.get("build") or {}).items())
        if isinstance(entry, dict) and entry.get("status") != "ok"
    ]


def load_benchmark_history(records_dir: Path) -> _History:
    """Load all benchmark records from `records_dir`, sorted oldest first."""
    raw_records: list[tuple[str, str, BenchmarkRecord]] = []
    if records_dir.is_dir():
        for path in sorted(records_dir.glob("*.json")):
            if path.name == "latest.json":
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and "scenarios" in data:
                raw_records.append((str(data.get("date", "")), path.name, data))

    raw_records.sort(key=lambda item: (item[0], item[1]))
    records = [_extract_record(data, name) for _, name, data in raw_records]
    latest_cells = _extract_latest_cells(raw_records[-1][2]) if raw_records else []
    latest_build_errors = (
        _extract_build_errors(raw_records[-1][2]) if raw_records else []
    )
    machines = sorted({r["machine"] for r in records if r["machine"]})
    default_machine = records[-1]["machine"] if records else ""

    return {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "scenarios": SCENARIO_META,
        "machines": machines,
        "default_machine": default_machine,
        "records": records,
        "latest_cells": latest_cells,
        "latest_build_errors": latest_build_errors,
    }


def export_benchmarks_site(records_dir: Path, out_dir: Path) -> _History:
    """Build the self-contained static `/benchmarks/` dashboard into `out_dir`."""
    payload = load_benchmark_history(records_dir)
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "benchmarks.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(UI_HTML, out_dir / "index.html")
    return payload


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Export the static Benchmarks dashboard."
    )
    parser.add_argument("--records", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks-site")
    args = parser.parse_args(argv)

    payload = export_benchmarks_site(args.records, args.out)
    rel = args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out
    print(
        f"benchmarks-site: exported {rel} — {len(payload['records'])} record(s), "
        f"{len(payload['machines'])} platform(s), {len(payload['latest_cells'])} cell(s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
