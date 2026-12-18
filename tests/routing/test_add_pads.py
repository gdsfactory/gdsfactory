from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import collections.abc

import gdsfactory as gf
import pytest
from gdsfactory.component import Component
from gdsfactory.difftest import difftest
from pytest_regressions.data_regression import DataRegressionFixture


@gf.cell
def add_pads0() -> Component:
    c = gf.components.straight_heater_metal(length=101.0)
    c = gf.routing.add_pads_bot(
        component=c, port_names=("l_e4", "r_e4"), fanout_length=80
    )
    return c


components = [add_pads0]


@pytest.mark.parametrize("add_pads", [gf.routing.add_pads_bot, gf.routing.add_pads_top])
def test_default_component(
    add_pads: collections.abc.Callable[..., gf.Component],
) -> None:
    add_pads()


@pytest.fixture(params=components)
def component(request: pytest.FixtureRequest) -> gf.Component:
    return request.param()


def test_gds(component: Component, gds_ref: Callable[..., None]) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    difftest(component, dirpath=gds_ref)


def test_settings(component: Component, data_regression: DataRegressionFixture) -> None:
    """Avoid regressions when exporting settings."""
    data_regression.check(component.to_dict())


@pytest.mark.parametrize("add_pads", [gf.routing.add_pads_bot, gf.routing.add_pads_top])
def test_component_placed_once(
    add_pads: collections.abc.Callable[..., gf.Component],
) -> None:
    """The component is referenced once, not twice at the same position.

    `route_fiber_array`, which does the routing, places the component itself, so
    a placement after it writes every shape twice (issue #4971, fixed in the
    previous implementation by #4972 and lost when the tree was replaced).
    """
    c = gf.components.straight_heater_metal()
    cc = add_pads(c, port_names=("l_e4", "r_e4"), fanout_length=80)
    assert _references(cc, c.name) == 1


def _references(component: gf.Component, name: str) -> int:
    """How many times `name` appears anywhere in `component`'s instance tree."""
    return sum(
        (1 if inst.cell.name == name else 0) + _references(inst.cell, name)
        for inst in component.insts
    )
