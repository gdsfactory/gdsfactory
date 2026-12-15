from __future__ import annotations

from pathlib import Path

import gdsfactory as gf

_NETLISTS = Path(__file__).parent / "netlists"


def test_netlist_read_translated_rotated() -> None:
    filepath = _NETLISTS / "bend_mirror.yml"
    c = gf.read.from_yaml(filepath)
    assert len(c.insts) == 2, len(c.insts)


def regenerate_regression_test() -> None:
    c = gf.Component(name="test_netlist_yaml5")
    b1 = c.add_ref(gf.components.bend_circular())
    b1.name = "b1"
    b2 = c.add_ref(gf.components.bend_circular())
    b2.name = "b2"
    b2.dmirror_x(10)
    filepath = _NETLISTS / "bend_mirror.yml"
    n = c.get_netlist(connection_error_types={})
    c.write_netlist(n, filepath)
