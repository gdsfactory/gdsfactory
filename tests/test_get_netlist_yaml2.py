from __future__ import annotations

from pathlib import Path

import gdsfactory as gf
from gdsfactory.component import Component

_NETLISTS = Path(__file__).parent / "netlists"


@gf.cell
def straight_with_bend(radius: float = 10) -> Component:
    """Returns straight_with_bend interferometer with bend."""
    c = gf.Component()
    s = c.add_ref(gf.components.straight())
    bend = c.add_ref(gf.components.bend_euler(radius=radius))
    bend.connect("o1", s.ports["o2"], mirror=True)
    c.add_port("o1", port=s.ports["o1"])
    c.add_port("o2", port=bend.ports["o2"])
    return c


def test_netlist_read() -> None:
    filepath = _NETLISTS / "straight_with_bend.yml"
    c = gf.read.from_yaml(filepath)
    assert len(c.insts) == 2, len(c.insts)


def regenerate_regression_test() -> None:
    c = straight_with_bend()
    filepath = _NETLISTS / "straight_with_bend.yml"
    n = c.get_netlist()
    c.write_netlist(n, filepath)
