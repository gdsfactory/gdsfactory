"""A fallback chosen after a failed build still depends on what failed."""

import subprocess
import sys
from pathlib import Path

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("changed", ["layout", "source", "check"])
def test_failed_build_keeps_its_inputs(tmp_path: Path, changed: str) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="design"\n')
    # Dynamic imports keep the optional factory and its measurements out
    # of the calling module's static import fingerprint.
    (tmp_path / "design.py").write_text(
        """
import importlib
import gdsfactory as gf

@gf.cell
def intermediate():
    return importlib.import_module("check").checked().copy()

@gf.cell
def choose():
    print("BUILD")
    try:
        return intermediate().copy()
    except ValueError as exc:
        if str(exc) != "undersized":
            raise
        c = gf.Component()
        c.add_rectangle((1, 0), 0, 0, 1, 1)
        return c

@gf.cell
def parent():
    c = gf.Component()
    c << choose()
    return c
"""
    )

    def write(width: int, threshold: int) -> None:
        result = f"gf.c.straight(length={width}).copy()"
        if changed == "layout":
            c = gf.Component("sample")
            c.add_rectangle((2, 0), 0, 0, width, 2)
            c.write(tmp_path / "sample.gds")
            result = "gf.import_gds('sample.gds')"
        (tmp_path / "source.py").write_text(
            f"import gdsfactory as gf\n@gf.cell\ndef part():\n    return {result}\n"
        )
        (tmp_path / "check.py").write_text(
            "import importlib\n"
            "import gdsfactory as gf\n"
            "@gf.cell\n"
            "def checked():\n"
            "    item = importlib.import_module('source').part()\n"
            f"    if item.xsize < {threshold}:\n"
            "        raise ValueError('undersized')\n"
            "    return item.copy()\n"
        )

    script = """
import gdsfactory as gf
gf.open_store('cache')
import source, check, design
source.part()  # The failed call can consume a cache hit.
c = design.parent()
print(c.xsize, c.key)
assert design.parent().key == c.key
"""

    def lookup(expected: float, builds: int) -> str:
        out = subprocess.check_output(
            [sys.executable, "-c", script], cwd=tmp_path, text=True
        )
        width, key = out.splitlines()[-1].split()
        assert float(width) == expected
        assert out.splitlines().count("BUILD") == builds
        return key

    write(6, 10)
    fallback = lookup(1, 1)
    assert lookup(1, 0) == fallback
    # Change the size of the source file to avoid timestamp-based pyc reuse.
    if changed == "check":
        write(6, 3)
        expected = 6
    else:
        write(12, 10)
        expected = 12
    accepted = lookup(expected, 1)
    assert accepted != fallback
    assert lookup(expected, 0) == accepted
