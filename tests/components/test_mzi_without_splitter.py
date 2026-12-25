"""An interferometer without its splitter ends in the two open arms."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("name", ["mzi", "mzi2x2_2x2", "mzi_coupler"])
def test_the_open_arms_are_numbered_clockwise(name: str) -> None:
    c = gf.get_component(name, with_splitter=False)
    whole = gf.get_component(name)
    lower, upper = c["o1"], c["o2"]
    assert lower.orientation == upper.orientation == 180
    assert lower.center[0] == upper.center[0] == c.xmin > whole.xmin
    assert lower.center[1] < upper.center[1]
    # gdsfactory9 numbers the outputs from the top.
    assert all(port.orientation == 0 for port in c.ports if port.name > "o2")


def test_the_names_of_the_arm_ports_do_not_change_the_numbering() -> None:
    c = gf.components.mzi(with_splitter=False, port1="o2", port2="o1")
    assert c["o1"].center[1] < c["o2"].center[1]


def test_the_open_arms_keep_their_names_without_renaming() -> None:
    c = gf.components.mzi(with_splitter=False, auto_rename_ports=False)
    # gdsfactory 9.51.
    assert c["o1"].center == pytest.approx((15.5, 0.625))
    assert c["o2"].center == pytest.approx((15.5, -0.625))
    assert not [port.name for port in c.ports if port.name.startswith("in_")]
