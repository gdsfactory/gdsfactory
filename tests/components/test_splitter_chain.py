"""A splitter chain feeds each splitter from the outputs of the one before."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("splitter", ["mmi1x2", "mmi2x2"])
def test_the_chain_goes_on_from_the_upper_output(splitter: str) -> None:
    c = gf.components.splitter_chain(splitter=splitter, columns=3)
    cell = gf.get_component(splitter)
    upper, lower = cell.ports.filter(orientation=0)
    step_x = upper.center[0] - cell["o1"].center[0] + gf.components.bend_s().xsize
    step_y = upper.center[1] - cell["o1"].center[1] + 1.8
    for index, name in enumerate(["o2", "o3", "o4"]):
        x, y = lower.center
        assert c[name].center == pytest.approx((x + index * step_x, y + index * step_y))
        assert c[name].orientation == 0
    x, y = upper.center
    assert c["o5"].center == pytest.approx((x + 2 * step_x, y + 2 * step_y))


def test_only_optical_ports_continue_the_chain() -> None:
    @gf.cell
    def marked() -> gf.Component:
        c = gf.Component()
        splitter = c << gf.components.mmi1x2()
        c.add_port("mark", 5, 5, 0, "strip", port_type="placement")
        c.add_ports(splitter.ports)
        return c

    centers = [
        [port.center for port in gf.components.splitter_chain(splitter=cell).ports]
        for cell in (marked, gf.components.mmi1x2)
    ]
    assert centers[0] == centers[1]
