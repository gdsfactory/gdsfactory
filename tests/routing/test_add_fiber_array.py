from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import collections.abc
from functools import partial

import gdsfactory as gf
import pytest
from gdsfactory.component import Component
from gdsfactory.difftest import difftest
from pytest_regressions.data_regression import DataRegressionFixture


@gf.cell
def sample_fiber_array() -> Component:
    component = gf.components.coupler(gap=0.2, length=5.0)
    return gf.routing.add_fiber_array(component=component)


@gf.cell
def sample_excluded_ports() -> Component:
    component = gf.components.crossing()
    return gf.routing.add_fiber_array(component=component, excluded_ports=["o1"])


@gf.cell
def sample_fiber_single() -> Component:
    c = gf.components.coupler(gap=0.244, length=5.67)
    return gf.routing.add_fiber_single(component=c)


components = [sample_fiber_array, sample_fiber_single, sample_excluded_ports]


@pytest.fixture(params=components)
def component(request: pytest.FixtureRequest) -> Component:
    return request.param()  # type: ignore[no-any-return]


def test_gds(component: Component, gds_ref: Callable[..., None]) -> None:
    """Avoid regressions in GDS geometry shapes and layers."""
    difftest(component, dirpath=gds_ref)


def test_settings(component: Component, data_regression: DataRegressionFixture) -> None:
    """Avoid regressions when exporting settings."""
    settings = component.to_dict()
    data_regression.check(settings)


@pytest.mark.parametrize(
    ("bend_factory", "expected_prefix", "expected_p"),
    [
        pytest.param(
            lambda: partial(gf.components.bend_euler, p=0.5),
            "bend_euler",
            0.5,
            id="partial_bend_euler",
        ),
        pytest.param(
            lambda: gf.components.bend_circular,
            "bend_circular",
            None,
            id="callable_bend_circular",
        ),
        pytest.param(
            lambda: "bend_topic",
            "bend_topic",
            None,
            id="str_bend_topic",
        ),
        pytest.param(
            lambda: {"component": "bend_euler", "settings": {"p": 0.5}},
            "bend_euler",
            0.5,
            id="dict_bend_euler",
        ),
        pytest.param(
            lambda: gf.components.bend_circular(),
            "bend_circular",
            None,
            id="component_bend_circular",
        ),
    ],
)
def test_add_fiber_array_bend_specs(
    bend_factory: collections.abc.Callable[..., gf.Component],
    expected_prefix: str,
    expected_p: float | None,
) -> None:
    c = gf.routing.add_fiber_array(
        gf.components.mmi2x2(),
        bend=bend_factory(),
        cross_section="strip",
    )
    assert [p.name for p in c.ports] == [
        "o1",
        "o2",
        "o3",
        "o4",
        "loopback1",
        "loopback2",
    ]
    bends = [inst for inst in c.insts if "bend" in inst.cell.name]
    assert bends
    assert all(inst.cell.name.startswith(expected_prefix) for inst in bends)
    if expected_p is not None:
        assert all(inst.cell.settings.get("p", None) == expected_p for inst in bends)
    assert len(c.get_circuit()["nets"]) > 0
    assert c.stale_circuit_nets() == []


@pytest.mark.parametrize(
    "bend_factory",
    [
        pytest.param(
            lambda: partial(gf.components.bend_euler, p=0.5),
            id="partial_bend_euler",
        ),
        pytest.param(
            lambda: gf.components.bend_circular,
            id="callable_bend_circular",
        ),
        pytest.param(
            lambda: {"component": "bend_euler", "settings": {"p": 0.5}},
            id="dict_bend_euler",
        ),
        pytest.param(
            lambda: gf.components.bend_circular(),
            id="component_bend_circular",
        ),
    ],
)
def test_add_fiber_single_bend_specs(
    bend_factory: collections.abc.Callable[..., gf.Component],
) -> None:
    c = gf.routing.add_fiber_single(
        gf.components.mmi2x2(),
        bend=bend_factory(),
        cross_section="strip",
    )
    assert {p.name for p in c.ports} == {
        "o1",
        "o2",
        "o3",
        "o4",
        "loopback1",
        "loopback2",
    }
    assert len(c.get_circuit()["nets"]) > 0
    assert c.stale_circuit_nets() == []


@pytest.mark.parametrize("bboxes", [None, [(-100.0, -20.0, 100.0, 40.0)]])
@pytest.mark.parametrize("router", ["add_fiber_array", "add_fiber_single"])
def test_respects_active_project_dbu(
    router: str, bboxes: list[tuple[float, float, float, float]] | None
) -> None:
    def size(dbu: float) -> tuple[float, float]:
        with gf.build(tech=gf.gpdk.TECH.copy(dbu=dbu)):
            c = getattr(gf.routing, router)(
                gf.components.mzi(),
                bboxes=bboxes,
                avoid_component_bbox=bboxes is None,
            )
            return c.xsize, c.ysize

    assert size(0.005) == pytest.approx(size(0.001), abs=0.02)
