"""Freshness detection uses the root binding and the supporting Rust crates."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

if TYPE_CHECKING:
    import pathlib


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

import bench


class StaleExtensionTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        extension_path = self.root / "_gdsf.so"
        extension_path.touch()
        os.utime(extension_path, (1000, 1000))

        package = types.ModuleType("gdsfactory")
        extension = types.ModuleType("gdsfactory._gdsf")
        extension.__file__ = str(extension_path)
        package._gdsf = extension
        self.enterContext(mock.patch.object(bench, "ROOT", str(self.root)))
        self.enterContext(
            mock.patch.dict(
                sys.modules,
                {
                    "gdsfactory": package,
                    "gdsfactory._gdsf": extension,
                },
            )
        )

    def write_source(self, relative: str, modified: float) -> pathlib.Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// source\n")
        os.utime(path, (modified, modified))
        return path

    def test_root_binding_source_is_checked_recursively(self) -> None:
        relative = "src/binding/component.rs"
        self.write_source(relative, 1001)
        self.assertEqual(bench._stale_extension(), os.path.normpath(relative))

    def test_supporting_crates_are_still_checked(self) -> None:
        for crate in ("gdsf-sdk", "gdsf-db", "gdsf-types"):
            with self.subTest(crate=crate):
                relative = f"crates/{crate}/src/lib.rs"
                path = self.write_source(relative, 1001)
                self.assertEqual(bench._stale_extension(), os.path.normpath(relative))
                path.unlink()

    def test_sources_no_newer_than_the_extension_are_fresh(self) -> None:
        self.write_source("src/lib.rs", 999)
        self.write_source("crates/gdsf-sdk/src/lib.rs", 1000)
        self.assertIsNone(bench._stale_extension())

    def test_non_rust_files_do_not_mark_the_extension_stale(self) -> None:
        self.write_source("src/notes.md", 1001)
        self.assertIsNone(bench._stale_extension())


if __name__ == "__main__":
    unittest.main()
