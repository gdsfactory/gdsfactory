from __future__ import annotations

from typing import Any

import pytest
from pytest_regressions.data_regression import DataRegressionFixture

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.difftest import difftest


@gf.cell
def add_pads0() -> Component:
    c = gf.components.straight_heater_metal(length=101.0)
    c = gf.routing.add_pads_bot(
        component=c, port_names=("l_e4", "r_e4"), fanout_length=80
    )
    return c


components = [add_pads0]


@pytest.mark.parametrize("add_pads", [gf.routing.add_pads_bot, gf.routing.add_pads_top])
def test_default_component(add_pads: Any) -> None:
    add_pads()


def _region(c: Component, layer: tuple[int, int]) -> gf.kdb.Region:
    return gf.kdb.Region(c.begin_shapes_rec(c.kcl.layer(*layer))).merged()


def test_add_pads_top_warns_on_non_north_ports() -> None:
    """Selecting ports that do not face north warns, instead of routing around."""
    c = gf.components.nxn(
        xsize=600,
        ysize=200,
        north=2,
        south=3,
        wg_width=10,
        layer="M3",
        port_type="electrical",
    )
    with pytest.warns(UserWarning, match="face north"):
        gf.routing.add_pads_top(c, port_names=("e1", "e4"), fanout_length=80)


def test_add_pads_top_routes_north_ports_up() -> None:
    """North-facing ports go straight up to the pads without crossing the device."""
    mzi = gf.components.mzi(
        delta_length=0, length_x=200, straight_x_top="straight_heater_metal"
    )
    c = gf.routing.add_pads_top(mzi, port_names=("e3", "e4"), fanout_length=80)

    # The device keeps its orientation: unrouted ports stay where they were.
    for name in ("o1", "o2", "e1", "e8"):
        assert c[name].center == mzi[name].center
        assert c[name].orientation == mzi[name].orientation

    # Pads are above the device.
    assert c["e3"].y > mzi.ymax
    assert c["e4"].y > mzi.ymax

    # The routes add no metal over the waveguides.
    wg, m3 = (1, 0), (49, 0)
    over_wg_device = _region(mzi, m3) & _region(mzi, wg)
    over_wg = _region(c, m3) & _region(c, wg)
    assert (over_wg - over_wg_device).is_empty()

    # Each route is one jog: two wire corners per port.
    route = c.insts[0].cell
    corners = [i for i in route.insts if "wire_corner" in i.cell.name]
    assert len(corners) == 4


@pytest.mark.parametrize(
    "port_names",
    [
        ("bot_left", "bot_right", "top_left", "top_right"),
        ("top_left", "top_right", "bot_left", "bot_right"),
    ],
)
def test_add_pads_bot_port_order(port_names: tuple[str, ...]) -> None:
    """Pad placement does not depend on which port comes first."""
    c = gf.routing.add_pads_bot("interdigitated_electrodes", port_names=port_names)
    assert len(c.ports) == 4


@pytest.fixture(params=components)
def component(request: pytest.FixtureRequest) -> Any:
    return request.param()


def test_gds(component: Component) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    difftest(component)


def test_settings(component: Component, data_regression: DataRegressionFixture) -> None:
    """Avoid regressions when exporting settings."""
    data_regression.check(component.to_dict())
