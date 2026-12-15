from __future__ import annotations

from pathlib import Path

import gdsfactory as gf

_NETLISTS = Path(__file__).parent / "netlists"


def test_netlist_read() -> None:
    filepath = _NETLISTS / "mzi.yml"
    c = gf.read.from_yaml(filepath)
    assert len(c.insts) == 16, len(c.insts)


def regenerate_regression_test() -> None:
    c = gf.components.mzi(delta_length=0.123)
    filepath = _NETLISTS / "mzi.yml"
    n = c.get_netlist()
    c.write_netlist(n, filepath)
