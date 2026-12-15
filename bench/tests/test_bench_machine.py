"""The benchmark record's CI labelling: bench/bench.py.

Run in the benchmark environment:
    just bench-test
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

import bench


class BenchMachineTests(unittest.TestCase):
    def test_a_local_run_is_not_ci(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(bench._in_ci())
            self.assertNotIn("GitHub Actions", bench._machine())

    def test_a_github_run_is_labelled_and_marked(self) -> None:
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            self.assertTrue(bench._in_ci())
            self.assertTrue(bench._machine().startswith("GitHub Actions ("))


if __name__ == "__main__":
    unittest.main()
