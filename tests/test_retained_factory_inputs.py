"""A retained object can be stale even if its own factory did not change."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("kind", ["profile", "component"])
@pytest.mark.parametrize("prime", [False, True])
def test_retained_argument_checks_transitive_inputs(
    tmp_path: Path, kind: str, prime: bool
) -> None:
    script = """
import sys
import gdsfactory as gf
gf.open_store("store")
kind = sys.argv[1]

def declare(width):
    @gf.cell
    def part():
        c = gf.Component()
        c.add_rectangle((1, 0), 0, 0, width, 1)
        return c
    return part

@gf.cell
def carrier():
    c = gf.Component()
    c << part()
    return c

@gf.xsection
def stack():
    half = part().dxsize / 2
    return gf.CrossSection("track", [((2, 0), -half, half)], domain="optical")

@gf.cell
def panel(item=None):
    c = gf.Component()
    width = item.width if kind == "profile" else item.dxsize
    c.add_rectangle((3, 0), 0, 0, width, 1)
    return c

part = declare(4)
factory = stack if kind == "profile" else carrier
old = factory()
old_hit = factory()
part = declare(8)
current = factory()
assert old.revision == current.revision
if sys.argv[2] == "prime":
    assert panel(current).dxsize == 8
for item in (old, old_hit):
    try:
        panel(item)
    except RuntimeError as error:
        assert "item" in str(error) and "stale" in str(error)
    else:
        raise AssertionError("accepted a retained object from stale inputs")
assert panel(current).dxsize == 8
assert panel(factory()).key == panel(current).key
"""
    subprocess.run(
        [sys.executable, "-c", script, kind, "prime" if prime else "cold"],
        cwd=tmp_path,
        check=True,
    )
