"""Arguments that a cell once took and then dropped."""

from __future__ import annotations

from functools import partial

import gdsfactory as gf
import pytest
from gdsfactory.component_functions.pcms.cutback_2x2 import bendu_double


@gf.cell
def _marked_stack(size: tuple[float, float] = (10, 10)) -> gf.Component:
    c = gf.Component()
    c << gf.components.via_stack_m1_mtop(size=size)
    c.add_polygon([(0, 0), (1, 0), (1, 1)], layer=(99, 0))
    c.add_ports(c.insts[0].ports)
    return c


@pytest.mark.parametrize(
    "name", ["straight_heater_doped_rib", "straight_heater_doped_strip"]
)
def test_a_doped_heater_draws_the_rails_with_its_metal_stack(name: str) -> None:
    c = gf.get_component(name, via_stack_metal=_marked_stack)
    assert c.area((99, 0)) > 0


@gf.cell
def _overlong_straight(
    length: float = 10, cross_section: str = "strip"
) -> gf.Component:
    return gf.path.extrude(gf.path.straight(length + 7), cross_section)


def test_a_double_ring_hands_its_straight_to_the_couplers() -> None:
    default = gf.components.ring_double()
    longer = gf.components.ring_double(straight=_overlong_straight)
    assert longer["o1"].x == pytest.approx(default["o1"].x - 7)


def test_an_undercut_heater_records_its_resistance() -> None:
    c = gf.components.straight_heater_metal_undercut(length=320, ohms_per_square=2)
    # gdsfactory 9.51: a heater 2.5 um wide.
    assert c.info["resistance"] == pytest.approx(2 * 2.5 * 320)
    assert gf.components.straight_heater_metal_undercut().info["resistance"] == 0


def test_a_lumped_resonator_has_the_port_type_asked_for() -> None:
    c = gf.components.resonator_lumped(port_type="placement")
    assert [port.port_type for port in c.ports] == ["placement", "placement"]


@pytest.mark.parametrize("radius", [10, 25])
def test_the_double_bend_of_a_cutback_keeps_the_spacing_of_the_splitter(
    radius: float,
) -> None:
    c = bendu_double(
        "mmi2x2", bend180=partial(gf.components.bend_circular180, radius=radius)
    )
    assert c["o4"].y - c["o1"].y == pytest.approx(2 * radius)
    assert c["o1"].y - c["o2"].y == pytest.approx(1.25)
    assert c["o3"].y - c["o4"].y == pytest.approx(1.25)
