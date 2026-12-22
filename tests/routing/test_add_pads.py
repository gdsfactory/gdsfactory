from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import collections.abc

import gdsfactory as gf
import pytest
import shapely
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


def test_add_pads_top_routes_above_the_heater() -> None:
    """The north-facing contacts stay on the upper arm of the MZI (#4956)."""
    device = gf.c.mzi(
        delta_length=0, length_x=200, straight_x_top="straight_heater_metal"
    )
    names = ("e3", "e4")
    c = gf.routing.add_pads_top(device, port_names=names, fanout_length=80)
    for p in device.ports:
        q = c.ports[p.name]
        if p.name in names:
            assert q.y > device.ymax
        else:
            assert q.center == pytest.approx(p.center)
            assert q.orientation == p.orientation

    def shapes(cell: Component, layer: str) -> shapely.Geometry:
        polygons = cell.get_polygons()[gf.get_layer_tuple(layer)]
        return shapely.union_all([shapely.Polygon(p) for p in polygons])

    assert shapes(c, "WG").equals(shapes(device, "WG"))
    fanout = shapes(c, "M3") - shapes(device, "M3")
    assert fanout.bounds[1] >= device.ymax


@pytest.mark.parametrize("add_pads", [gf.routing.add_pads_bot, gf.routing.add_pads_top])
def test_no_electrical_contacts(
    add_pads: collections.abc.Callable[..., gf.Component],
) -> None:
    with pytest.raises(ValueError, match="did not match any ports"):
        add_pads(gf.c.straight())


def test_add_pads_top_selects_before_reflection() -> None:
    device = gf.c.straight_heater_metal()
    c = gf.routing.add_pads_top(
        device,
        select_ports=lambda ports: [p for p in ports if p.orientation == 90],
        fanout_length=80,
    )
    for name in ("l_e2", "r_e2"):
        assert c.ports[name].y > device.ymax
    for name in ("l_e4", "r_e4"):
        assert c.ports[name].center == device.ports[name].center


def test_add_pads_top_warns_on_south_facing_ports() -> None:
    from gdsfactory._migration import GdsfDivergenceWarning

    device = gf.c.straight_heater_metal()
    with pytest.warns(GdsfDivergenceWarning, match="south-facing"):
        gf.routing.add_pads_top(device, port_names=("l_e4", "r_e4"), fanout_length=80)


@pytest.mark.parametrize("top", [False, True])
@pytest.mark.parametrize(("length", "corners"), [(320, 4), (80, 8)])
def test_pad_fanout_leaves_room_for_both_tapers(
    top: bool, length: float, corners: int
) -> None:
    """A successful placement can still run metal back over its taper (#4970)."""
    device = gf.c.straight_heater_metal(length=length)
    add_pads = gf.routing.add_pads_top if top else gf.routing.add_pads_bot
    names = ("l_e2", "r_e2") if top else ("l_e4", "r_e4")
    c = add_pads(device, port_names=names)
    row = c.insts[0].cell if top else c
    cells = [inst.cell.function_name for inst in row.insts]
    assert cells.count("taper_electrical") == 4
    assert cells.count("wire_corner") == corners
    metal = [shapely.Polygon(p) for p in c.get_polygons()[gf.get_layer_tuple("M3")]]
    assert sum(p.area for p in metal) == pytest.approx(shapely.union_all(metal).area)
    assert row.stale_circuit_nets() == []


def test_pad_spacing_uses_the_nearest_contact() -> None:
    device = gf.c.interdigitated_electrodes()
    names = ("top_left", "top_right", "bot_left", "bot_right")
    high_first = gf.routing.add_pads_bot(device, port_names=names)
    low_first = gf.routing.add_pads_bot(device, port_names=names[::-1])
    assert high_first.ymin == low_first.ymin
    for c in (high_first, low_first, gf.routing.add_pads_top(device)):
        # The two electrodes must remain separate even with the pads attached.
        assert len(c.get_polygons(merge=True)[gf.get_layer_tuple("M3")]) == 2


def test_pad_fanout_auto_taper_false_keeps_existing_spacing() -> None:
    device = gf.c.nxn(
        xsize=200,
        ysize=50,
        west=0,
        east=0,
        north=0,
        south=2,
        wg_width=10,
        layer="M3",
        port_type="electrical",
    )
    pad = gf.c.pad(size=(10, 10))
    c_no_taper = gf.routing.add_pads_bot(
        device, pad=pad, fanout_length=10, pad_pitch=67, auto_taper=False
    )
    c_taper = gf.routing.add_pads_bot(
        device, pad=pad, fanout_length=10, pad_pitch=67, auto_taper=True
    )
    # Without auto-taper, the auto-taper clearance floor does not push the pad row out.
    assert c_no_taper.ymin > c_taper.ymin


@pytest.mark.parametrize("add_pads", [gf.routing.add_pads_bot, gf.routing.add_pads_top])
def test_component_placed_once(
    add_pads: collections.abc.Callable[..., gf.Component],
) -> None:
    """The component is referenced once, not twice at the same position.

    `add_pads_bot` passes its placed instance to `route_fiber_array`. A
    second placement would write every shape twice (issue #4971).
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
