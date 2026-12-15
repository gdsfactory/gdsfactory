from __future__ import annotations

from pathlib import Path

import gdsfactory as gf

_NETLISTS = Path(__file__).parent / "netlists"


def test_netlist_read_translated_rotated() -> None:
    filepath = _NETLISTS / "bend_translated_rotated.yml"
    c = gf.read.from_yaml(filepath)
    assert len(c.insts) == 2, len(c.insts)


def regenerate_regression_test() -> None:
    c = gf.Component(name="test_netlist_yaml4")
    ref = c.add_ref(gf.components.bend_circular())
    ref.name = "b1"
    ref = c.add_ref(gf.components.bend_circular())
    ref.name = "b2"
    ref.dmovex(10)
    ref.dmirror()
    ref.rotate(180)
    filepath = _NETLISTS / "bend_translated_rotated.yml"
    n = c.get_netlist()
    c.write_netlist(n, filepath)
