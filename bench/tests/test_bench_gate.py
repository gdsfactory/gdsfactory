"""The advisory benchmark gate: bench/bench_gate.py.

Run in the benchmark environment:
    just bench-test
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

import bench_gate


def record(
    revision: str,
    *,
    machine: str = "Darwin arm64",
    import_ms: float = 300.0,
    library_ms: float = 1000.0,
) -> dict:
    """A minimal record with the rows the gate reads."""

    def samples(value: float) -> list[float]:
        return [value, value, value]

    return {
        "revision": revision,
        "dirty": False,
        "date": "2026-11-01T00:00:00",
        "machine": machine,
        "python": "3.13.15",
        "gdsf_version": "10.0.0rc0",
        "scenarios": {
            "import": {
                "gdsf/disk/empty": samples(import_ms),
                "gdsf/disk/warm": samples(import_ms),
            },
            "library": {"gdsf/disk": samples(library_ms)},
            "rerun": {
                "gdsf/disk": [
                    {"ms": library_ms, "import_ms": import_ms, "calls_ms": 1.0}
                ]
            },
        },
    }


class BenchGateTests(unittest.TestCase):
    def test_a_slower_row_warns(self) -> None:
        lines, warned = bench_gate.compare(
            record("base", import_ms=300.0), record("head", import_ms=400.0), 20.0
        )
        self.assertTrue(warned)
        self.assertTrue(any("1.33x" in line and ":warning:" in line for line in lines))

    def test_a_smaller_change_does_not_warn(self) -> None:
        lines, warned = bench_gate.compare(
            record("base", import_ms=300.0), record("head", import_ms=330.0), 20.0
        )
        self.assertFalse(warned)
        self.assertTrue(any("1.10x" in line for line in lines))

    def test_a_different_machine_is_named_not_compared_silently(self) -> None:
        lines, _ = bench_gate.compare(
            record("base", machine="Linux x86_64"),
            record("head", machine="Darwin arm64"),
            20.0,
        )
        self.assertTrue(any("different machines" in line for line in lines))

    def test_a_faster_row_does_not_warn(self) -> None:
        _, warned = bench_gate.compare(
            record("base", library_ms=1000.0), record("head", library_ms=200.0), 20.0
        )
        self.assertFalse(warned)


if __name__ == "__main__":
    unittest.main()
