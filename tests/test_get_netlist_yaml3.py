from __future__ import annotations

from pathlib import Path

import gdsfactory as gf

_NETLISTS = Path(__file__).parent / "netlists"


def test_netlist_read_rotated() -> None:
    filepath = _NETLISTS / "bend_rotated.yml"
    c = gf.read.from_yaml(filepath)
    assert len(c.insts) == 1, len(c.insts)


def regenerate_regression_test() -> None:
    c = gf.Component(name="test_get_netlist_yaml3")
    ref = c.add_ref(gf.components.bend_circular())
    ref.rotate(30)
    filepath = _NETLISTS / "bend_rotated.yml"
    n = c.get_netlist()
    c.write_netlist(n, filepath)
