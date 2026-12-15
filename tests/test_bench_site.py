"""Tests for scripts/bench_site.py (static historical Benchmarks dashboard)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import bench_site


def _make_record(rev: str, date: str, lib_disk: float) -> dict:
    return {
        "revision": rev,
        "date": date,
        "machine": "x86_64-linux",
        "python": "3.14.2",
        "gdsf_version": "0.1.0",
        "storages": {
            "disk": {"path": "target/bench", "filesystem": "ext4"},
            "ram": {"path": "/dev/shm", "filesystem": "tmpfs"},
        },
        "build": {
            "gdsfactory.components.straight": {"status": "ok"},
            "gdsfactory.components.pack_doe": {
                "status": "error",
                "reason": "TypeError: missing doe",
            },
        },
        "scenarios": {
            "import": {
                "gdsf/disk/warm": [45.0, 50.0, 55.0],
                "gdsf/ram/warm": [40.0, 42.0, 44.0],
            },
            "library": {
                "gdsf/disk": [lib_disk],
                "gdsf/ram": [lib_disk * 0.5],
            },
            "rerun": {
                "gdsf/disk": [{"ms": 120.0}, {"ms": 130.0}],
                "gdsf/ram": [{"ms": 100.0}],
            },
            "compose": {
                "references": 1000,
                "children": 1,
                "gdsf/disk": [30.0],
                "gdsf/ram": [25.0],
            },
            "compose_rerun": {
                "references": 1000,
                "children": 1,
                "gdsf/disk": [{"ms": 80.0}],
                "gdsf/ram": [{"ms": 70.0}],
            },
            "cells": {
                "gdsfactory.components.straight": {
                    "gdsf/disk": {"cold": [0.5], "hit": [0.05]},
                    "gdsf/ram": {"cold": [0.4], "hit": [0.04]},
                }
            },
        },
    }


def _make_older_record(rev: str, date: str) -> dict:
    """A record from before the benchmark timed only the SDK: gdsfactory9
    timings, an equivalence map, no build map, storages as a list."""
    record = _make_record(rev, date, 300.0)
    del record["build"], record["gdsf_version"]
    record["storages"] = ["disk", "ram"]
    record["gdsfactory"] = "9.0.0"
    record["equivalence"] = {"gdsfactory.components.straight": {"status": "same"}}
    s = record["scenarios"]
    s["import"]["gdsfactory"] = [900.0]
    s["library"]["gdsfactory"] = [2000.0]
    s["rerun"]["gdsfactory"] = [{"ms": 2500.0}]
    s["compose"]["gdsfactory"] = [300.0]
    s["compose_rerun"]["gdsfactory"] = [{"ms": 1600.0}]
    s["cells"]["gdsfactory.components.straight"]["gdsfactory"] = {
        "cold": [5.0],
        "hit": [0.5],
    }
    return record


def test_export_benchmarks_site(tmp_path: Path) -> None:
    rec_dir = tmp_path / "benchmarks"
    rec_dir.mkdir()
    (rec_dir / "latest.json").write_text(
        json.dumps(_make_record("ignored", "2099-01-01T00:00:00Z", 1.0)),
        encoding="utf-8",
    )
    (rec_dir / "ccc3333.json").write_text(
        json.dumps(_make_record("ccc3333", "2026-12-11T07:00:00Z", 200.0)),
        encoding="utf-8",
    )
    (rec_dir / "bbb2222.json").write_text(
        json.dumps(_make_record("bbb2222", "2026-12-10T07:00:00Z", 250.0)),
        encoding="utf-8",
    )
    (rec_dir / "aaa1111.json").write_text(
        json.dumps(_make_older_record("aaa1111", "2026-12-09T07:00:00Z")),
        encoding="utf-8",
    )

    out_dir = tmp_path / "benchmarks-site"
    payload = bench_site.export_benchmarks_site(rec_dir, out_dir)

    assert (out_dir / "index.html").exists()
    assert (out_dir / "data/benchmarks.json").exists()
    assert [r["short_rev"] for r in payload["records"]] == [
        "aaa1111",
        "bbb2222",
        "ccc3333",
    ]

    latest = payload["records"][-1]
    assert latest["gdsf_version"] == "0.1.0"
    assert latest["storages"] == ["disk", "ram"]
    assert latest["build"] == {"ok": 1, "error": 1}
    assert latest["metrics"]["import"] == {"gdsf_ms": 50.0, "gdsf_ram_ms": 42.0}
    assert latest["metrics"]["library"] == {"gdsf_ms": 200.0, "gdsf_ram_ms": 100.0}
    assert latest["metrics"]["rerun"]["gdsf_ms"] == 125.0
    assert latest["metrics"]["compose"]["references"] == 1000
    assert latest["metrics"]["compose_rerun"]["gdsf_ram_ms"] == 70.0
    assert latest["metrics"]["cells_cold"] == {"gdsf_ms": 0.5, "gdsf_ram_ms": 0.4}
    assert latest["metrics"]["cells_hit"] == {"gdsf_ms": 0.05, "gdsf_ram_ms": 0.04}

    # An older record's gdsfactory9 timings and equivalence map are ignored; its
    # own timings stay in the history.
    older = payload["records"][0]
    assert older["build"] == {}
    assert older["metrics"]["library"] == {"gdsf_ms": 300.0, "gdsf_ram_ms": 150.0}
    assert "gdsfactory" not in json.dumps(older["metrics"])
    assert "equivalence" not in older

    assert payload["latest_cells"] == [
        {
            "name": "straight",
            "gdsf_cold_ms": 0.5,
            "gdsf_hit_ms": 0.05,
            "gdsf_ram_cold_ms": 0.4,
            "gdsf_ram_hit_ms": 0.04,
        }
    ]
    assert payload["latest_build_errors"] == [
        {"name": "pack_doe", "reason": "TypeError: missing doe"}
    ]
