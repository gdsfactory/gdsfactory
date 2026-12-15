"""The benchmark's record comparison: bench/bench.py.

Run in the benchmark environment:
    just bench-test
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

import bench


class ComparisonLabelTests(unittest.TestCase):
    def test_unique_short_names_match_across_moves(self) -> None:
        old = [
            "gdsfactory.components.waveguides.straight",
            "gdsfactory.components.bends.bend_euler",
        ]
        new = [
            "gdsfactory.components.waveguides.straight.straight",
            "gdsfactory.components.bends.bend_euler.bend_euler",
        ]
        labels = bench.comparison_labels(old, new)
        self.assertEqual(labels[old[0]], labels[new[0]])
        self.assertEqual(labels[old[1]], labels[new[1]])

    def test_ambiguous_names_are_not_collapsed(self) -> None:
        names = ["gdsfactory.components.a.straight", "gdsfactory.components.b.straight"]
        labels = bench.comparison_labels(names, ["gdsfactory.components.new.straight"])
        self.assertEqual(len(set(labels.values())), 3)
        self.assertEqual(labels[names[0]], "a.straight")

    def test_comparison_matches_moved_cells(self) -> None:
        def record(name: str, revision: str, cold: float) -> dict[str, object]:
            return {
                "revision": revision,
                "dirty": False,
                "date": "2026-10-15",
                "build": {name: {"status": "ok"}},
                "scenarios": {
                    "import": {},
                    "library": {},
                    "rerun": {},
                    "cells": {name: {"gdsf/disk": {"cold": [cold], "hit": [0.1]}}},
                },
            }

        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.json", Path(directory) / "b.json"
            a.write_text(
                json.dumps(
                    record("gdsfactory.components.waveguides.straight", "before", 1.0)
                )
            )
            b.write_text(
                json.dumps(
                    record(
                        "gdsfactory.components.waveguides.straight.straight",
                        "after",
                        2.0,
                    )
                )
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                bench.compare(a, b)
        self.assertIn(
            "| straight cold gdsf/disk | 1.00 | 2.00 | 2.00x |", output.getvalue()
        )
        self.assertNotIn("different cells", output.getvalue())

    def test_comparison_ignores_upstream_timings_in_older_records(self) -> None:
        name = "gdsfactory.components.waveguides.straight.straight"
        old = {
            "revision": "before",
            "dirty": False,
            "date": "2026-10-15",
            "gdsfactory": "9.51.0",
            "equivalence": {name: {"status": "same"}},
            "scenarios": {
                "import": {"gdsf/disk/warm": [40.0], "gdsfactory": [900.0]},
                "library": {"gdsf/disk": [200.0], "gdsfactory": [2000.0]},
                "rerun": {"gdsf/disk": [{"ms": 120.0}], "gdsfactory": [{"ms": 2500.0}]},
                "compose": {
                    "references": 10,
                    "gdsf/disk": [30.0],
                    "gdsfactory": [300.0],
                },
                "cells": {
                    name: {
                        "gdsf/disk": {"cold": [1.0], "hit": [0.1]},
                        "gdsfactory": {"cold": [5.0], "hit": [0.5]},
                    }
                },
            },
        }
        new = {
            "revision": "after",
            "dirty": False,
            "date": "2026-12-15",
            "build": {name: {"status": "ok"}},
            "scenarios": {
                "import": {"gdsf/disk/warm": [44.0]},
                "library": {"gdsf/disk": [220.0]},
                "rerun": {"gdsf/disk": [{"ms": 132.0}]},
                "compose": {"references": 10, "gdsf/disk": [33.0]},
                "cells": {name: {"gdsf/disk": {"cold": [1.1], "hit": [0.1]}}},
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.json", Path(directory) / "b.json"
            a.write_text(json.dumps(old))
            b.write_text(json.dumps(new))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                bench.compare(a, b)
        text = output.getvalue()
        self.assertIn("| library gdsf/disk | 200.00 | 220.00 | 1.10x |", text)
        self.assertIn("| straight cold gdsf/disk | 1.00 | 1.10 | 1.10x |", text)
        self.assertNotIn("gdsfactory |", text)


if __name__ == "__main__":
    unittest.main()
