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


@pytest.fixture(params=components)
def component(request: pytest.FixtureRequest) -> Any:
    return request.param()


def test_gds(component: Component) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    difftest(component)


def test_settings(component: Component, data_regression: DataRegressionFixture) -> None:
    """Avoid regressions when exporting settings."""
    data_regression.check(component.to_dict())


@pytest.mark.parametrize("add_pads", [gf.routing.add_pads_bot, gf.routing.add_pads_top])
def test_component_placed_once(add_pads: Any) -> None:
    """The component is referenced once, not twice at the same position."""
    c = gf.components.straight_heater_metal()
    cc = add_pads(c, port_names=("l_e4", "r_e4"), fanout_length=80)
    it = cc.kdb_cell.begin_instances_rec()
    it.targets = [c.cell_index()]
    assert sum(1 for _ in it.each()) == 1
