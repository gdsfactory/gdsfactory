"""gdsfactory's pad routers hand their `**kwargs` on: `add_electrical_pads_top_dc`
to `route_bundle_electrical`, and `add_pads_bot`/`add_pads_top` to
`route_fiber_array`. gdsfactory10 forwards the same arguments explicitly."""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory._migration import GdsfDivergenceWarning
from gdsfactory.port import select_ports_electrical

if TYPE_CHECKING:
    import types


# `gdsfactory.routing.route_bundle` is the function; the module is in sys.modules.
route_bundle_module = sys.modules["gdsfactory.routing.route_bundle"]
route_fiber_array_module = sys.modules["gdsfactory.routing.route_fiber_array"]


@pytest.fixture(autouse=True)
def _divergence_is_an_error() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("error", GdsfDivergenceWarning)
        yield


def _wire() -> gf.Component:
    return gf.components.wire_straight(length=200)


def _dc(**kwargs: object) -> gf.Component:
    return gf.routing.add_electrical_pads_top_dc(_wire(), **kwargs)


def _routes(component: gf.Component) -> list[np.ndarray]:
    """The metal route polygons (the wire and the pads are closed rectangles)."""
    return [
        np.asarray(polygon)
        for polygon in component.get_polygons()[(49, 0)]
        if len(polygon) > 5
    ]


def _pad_end_width(route: np.ndarray) -> float:
    """A route's width where it lands on its pad (its topmost edge)."""
    top = route[np.isclose(route[:, 1], route[:, 1].max())]
    return round(float(np.ptp(top[:, 0])), 3)


def _first_corner_y(route: np.ndarray) -> float:
    """The centre line of a route's first corner, above its start port."""
    ys = sorted({round(float(y), 3) for y in route[:, 1]})
    return (ys[1] + ys[2]) / 2


def _spy(
    monkeypatch: pytest.MonkeyPatch, module: types.ModuleType, name: str
) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []
    original = getattr(module, name)

    def spy(*args: object, **kwargs: object) -> list[gf.Spine]:
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    return calls


DC_FORWARDED = {
    "route_width": 12.0,
    "start_straight_length": 4.0,
    "end_straight_length": 6.0,
    "separation": 7.0,
    "sort_ports": True,
    "auto_taper": True,
    "taper": "taper",
    "bboxes": [(60, 20, 140, 60)],
    "waypoints": None,
    "steps": None,
    "start_angles": 90,
    "end_angles": 270,
    "layer_label": (201, 0),
    "show_waypoints": False,
    "layer_marker": (202, 0),
}


@pytest.mark.parametrize("name", sorted(DC_FORWARDED))
def test_add_electrical_pads_top_dc_forwards(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    calls = _spy(monkeypatch, route_bundle_module, "route_bundle_electrical")
    value = DC_FORWARDED[name]
    if name == "waypoints":
        value = [(100, 30), (100, 60)]
    if name == "steps":
        value = [{"x": 100, "y": 30}, {"y": 60}]
    _dc(**{name: value})
    (kwargs,) = calls
    assert kwargs[name] == value
    assert kwargs["cross_section"] == "metal_routing"


def test_add_electrical_pads_top_dc_defaults_match_route_bundle_electrical() -> None:
    import inspect

    dc = inspect.signature(gf.routing.add_electrical_pads_top_dc).parameters
    rbe = inspect.signature(gf.routing.route_bundle_electrical).parameters
    for name in DC_FORWARDED:
        assert dc[name].default == rbe[name].default, name


def test_add_electrical_pads_top_dc_route_width_widens_the_wire() -> None:
    # gdsfactory resolves `get_cross_section("metal_routing", width=20)`: the
    # route is 20 µm wide, not the cross-section's 10 µm.
    assert {_pad_end_width(r) for r in _routes(_dc())} == {10.0}
    assert {_pad_end_width(r) for r in _routes(_dc(route_width=20))} == {20.0}


def test_add_electrical_pads_top_dc_start_straight_length_lifts_the_corner() -> None:
    # The first corner sits at y = 8 by default (as gdsfactory's), and 30 µm
    # higher with `start_straight_length=30` (gdsfactory's corner is at 38).
    assert {_first_corner_y(r) for r in _routes(_dc())} == {8.0}
    assert {_first_corner_y(r) for r in _routes(_dc(start_straight_length=30))} == {
        38.0
    }


def test_add_electrical_pads_top_dc_layer_label_labels_every_route() -> None:
    labels = _dc(layer_label=(201, 0)).labels()
    assert len(labels) == 2
    assert {label[3:] for label in labels} == {(201, 0)}


def test_add_electrical_pads_top_dc_markers_need_a_layer() -> None:
    c = _dc(waypoints=[(100, 30), (100, 60)], layer_marker=(202, 0))
    assert (202, 0) in c.get_polygons()


@pytest.mark.parametrize("name", ["radius", "bend", "port1", "allow_width_mismatch"])
def test_add_electrical_pads_top_dc_removed_arguments_warn(name: str) -> None:
    with pytest.raises(GdsfDivergenceWarning, match=name):
        _dc(**{name: 5})


def test_add_electrical_pads_top_dc_routes_only_electrical_ports() -> None:
    # gdsfactory's `select_ports_electrical` is `select_ports(port_type=
    # "electrical")`: the heater's optical o1/o2 get no pad.
    c = gf.routing.add_electrical_pads_top_dc(gf.components.straight_heater_metal())
    (pads,) = [i for i in c.insts if i.cell.name.startswith("pad_array")]
    assert pads.cell.name.startswith("pad_array270_C8_")


def test_select_ports_electrical_skips_optical_ports() -> None:
    ports = list(gf.components.straight_heater_metal().ports)
    names = [port.name for port in select_ports_electrical(ports)]
    assert names == ["l_e1", "l_e2", "l_e3", "l_e4", "r_e1", "r_e2", "r_e3", "r_e4"]


def test_route_bundle_electrical_route_width_overrides_the_cross_section() -> None:
    def width(**kwargs: object) -> float:
        c = gf.Component()
        p1 = c << gf.components.pad_array(columns=1, port_orientation=90)
        p2 = c << gf.components.pad_array(columns=1, port_orientation=270)
        p2.move((0, 300))
        gf.routing.route_bundle_electrical(
            c,
            [p1.ports["e11"]],
            [p2.ports["e11"]],
            cross_section="metal_routing",
            **kwargs,
        )
        (route,) = [
            np.asarray(p)
            for p in c.get_polygons()[(49, 0)]
            if np.ptp(np.asarray(p)[:, 1]) > 100
        ]
        return round(float(np.ptp(route[:, 0])), 3)

    assert width() == 10.0
    assert width(route_width=4) == 4.0
    assert width(width=6) == 6.0


PADS_FORWARDED = {
    "start_angles": 270,
    "end_angles": 90,
    "layer_label": (201, 0),
    "show_waypoints": True,
    "layer_marker": (202, 0),
}


@pytest.mark.parametrize("function", ["add_pads_bot", "add_pads_top"])
@pytest.mark.parametrize("name", sorted(PADS_FORWARDED))
def test_add_pads_forwards(
    monkeypatch: pytest.MonkeyPatch, function: Callable[..., gf.Component], name: str
) -> None:
    calls = _spy(monkeypatch, route_fiber_array_module, "route_fiber_array")
    kwargs = {name: PADS_FORWARDED[name]}
    if name == "show_waypoints":
        kwargs.update(layer_marker=(202, 0))
    getattr(gf.routing, function)(**kwargs)
    (forwarded,) = calls
    assert forwarded[name] == PADS_FORWARDED[name]
    assert "allow_width_mismatch" not in forwarded


def test_add_pads_bot_layer_label_labels_every_route() -> None:
    # `add_pads_top` forwards it too (test_add_pads_forwards); its labels sit in
    # the referenced bottom cell, which `route_fiber_array` stores as an
    # anonymous "cell" that a store can alias, so they are only checked here.
    labels = gf.routing.add_pads_bot(layer_label=(201, 0)).labels()
    assert len(labels) == 4
    assert {label[3:] for label in labels} == {(201, 0)}


@pytest.mark.parametrize("function", ["add_pads_bot", "add_pads_top"])
def test_add_pads_defaults_do_not_warn(function: Callable[..., gf.Component]) -> None:
    # `allow_width_mismatch=True` is gdsfactory's default; it stays in the
    # signature and is no longer handed to `route_fiber_array`, which refuses it.
    getattr(gf.routing, function)()


@pytest.mark.parametrize("function", ["add_pads_bot", "add_pads_top"])
def test_add_pads_allow_width_mismatch_is_removed(
    function: Callable[..., gf.Component],
) -> None:
    with pytest.raises(GdsfDivergenceWarning, match="width matching"):
        getattr(gf.routing, function)(allow_width_mismatch=False)


@pytest.mark.parametrize("name", ["taper", "sbend"])
def test_add_pads_pending_arguments_warn(name: str) -> None:
    with pytest.raises(GdsfDivergenceWarning, match=name):
        gf.routing.add_pads_bot(**{name: "taper"})
