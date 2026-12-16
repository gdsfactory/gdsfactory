"""A reference still names a dependency inside a map or sequence."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("kind", ["profile", "component"])
@pytest.mark.parametrize("stale", [False, True])
def test_structured_factory_input(tmp_path: Path, kind: str, stale: bool) -> None:
    script = """
import sys
import gdsfactory as gf
gf.open_store("store")
kind = sys.argv[1]
calls = []

def declare(width):
    @gf.xsection
    def profile():
        return gf.CrossSection(
            "track", [((1, 0), -width / 2, width / 2)], domain="optical"
        )

    @gf.cell
    def contact():
        c = gf.Component()
        c.add_rectangle((1, 0), 0, 0, width, 1)
        return c

    return profile() if kind == "profile" else contact()

@gf.cell
def measure(parts=None):
    part = parts["items"][0]
    width = part.width if kind == "profile" else part.dxsize
    calls.append(width)
    c = gf.Component()
    c.add_rectangle((2, 0), 0, 0, width, 1)
    return c

def build(item):
    return measure({"items": [item], "kind": "literal"})

first = declare(2)
old = build(first)
assert old.dxsize == 2
assert build(first).key == old.key
current = declare(6)
assert first.revision != current.revision
if sys.argv[2] == "stale":
    try:
        build(first)
    except RuntimeError as error:
        assert "another revision" in str(error)
        assert "parts" in str(error)
    else:
        raise AssertionError("a nested stale object reached the cache")
new = build(current)
assert new.dxsize == 6, (new.dxsize, calls)
assert new.key != old.key
assert build(current).key == new.key
assert calls == [2, 6]
"""
    subprocess.run(
        [sys.executable, "-c", script, kind, "stale" if stale else "fresh"],
        cwd=tmp_path,
        check=True,
    )
