"""gdsfactory's fiber-array routers hand their `**kwargs` on: `add_fiber_array`
and `add_fiber_single` to `route_fiber_array`, and that to `route_bundle`.
gdsfactory10 forwards the same arguments explicitly."""

from __future__ import annotations

import warnings
from collections.abc import Iterator

import gdsfactory as gf
import pytest
from gdsfactory._migration import GdsfDivergenceWarning


@pytest.fixture(autouse=True)
def _divergence_is_an_error() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", GdsfDivergenceWarning)
        yield


def _routed(**kwargs: object) -> gf.Component:
    top = gf.Component()
    ref = top << gf.components.mmi1x2()
    gf.routing.route_fiber_array(top, ref, with_loopback=False, **kwargs)
    return top


def _grating_xs(component: gf.Component) -> list[float]:
    return sorted(round(i.x, 3) for i in component.insts if "grating" in i.cell.name)


def test_force_manhattan_shifts_the_grating_row() -> None:
    # The mmi's west port sits 7 µm from a grating: too close for a bend
    # pair, so gdsfactory 9.51 moves the row by that 8.5 µm offset.
    assert _grating_xs(_routed()) == [-120.0, 7.0, 134.0]
    assert _grating_xs(_routed(force_manhattan=True)) == [-111.5, 15.5, 142.5]


def test_route_width_widens_the_route() -> None:
    top = _routed(route_width=0.8)
    links = [i for i in top.insts if i.cell.name.startswith(("straight", "bend"))]
    tapers = [i for i in top.insts if i.cell.name.startswith("taper")]
    assert {round(p.width, 3) for i in links for p in i.ports} == {0.8}
    # As `route_bundle(auto_taper=True)`: each end tapers from the 0.5 µm port.
    assert len(tapers) == 6
    assert {tuple(round(p.width, 3) for p in i.ports) for i in tapers} == {(0.5, 0.8)}


def test_grating_indices_must_fill_a_line() -> None:
    with pytest.raises(ValueError, match="grating_indices has 2 slots for 3 ports"):
        _routed(grating_indices=[0, 1])


def test_waypoints_reach_route_bundle() -> None:
    def columns(component: gf.Component) -> set[float]:
        return {
            round(i.x, 2)
            for i in component.insts
            if i.cell.name.startswith("straight") and i.ysize > i.xsize
        }

    routed = _routed(waypoints=[(40, 0), (40, -60)])
    # The bundle runs down the corridor: its middle lane on x = 40.
    assert 40.0 not in columns(_routed())
    assert 40.0 in columns(routed)


def test_layer_label_labels_every_route() -> None:
    labels = _routed(layer_label=(10, 0)).labels()
    assert len(labels) == 3
    assert {label[3:] for label in labels} == {(10, 0)}


@pytest.mark.parametrize("name", ["taper", "sbend"])
def test_pending_arguments_warn(name: str) -> None:
    with pytest.raises(GdsfDivergenceWarning, match=name):
        _routed(**{name: "taper"})


def test_allow_width_mismatch_is_removed() -> None:
    with pytest.raises(GdsfDivergenceWarning, match="width matching"):
        _routed(allow_width_mismatch=True)


def test_add_fiber_array_forwards_to_route_fiber_array() -> None:
    plain = gf.routing.add_fiber_array(gf.components.mmi1x2(), with_loopback=False)
    shifted = gf.routing.add_fiber_array(
        gf.components.mmi1x2(), with_loopback=False, force_manhattan=True
    )
    assert _grating_xs(plain) == [-120.0, 7.0, 134.0]
    assert _grating_xs(shifted) == [-111.5, 15.5, 142.5]
    with pytest.raises(ValueError, match="grating_indices"):
        gf.routing.add_fiber_array(gf.components.mmi1x2(), grating_indices=[0])


def test_add_fiber_array_needs_optical_ports() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pad = gf.components.pad()
    with pytest.raises(ValueError, match="no optical ports"):
        gf.routing.add_fiber_array(pad)


def test_add_fiber_single_forwards_to_both_passes() -> None:
    c = gf.routing.add_fiber_single(
        gf.components.mmi1x2(), with_loopback=False, layer_label=(10, 0)
    )
    # One label per route: the west input's in the first pass's cell, the
    # two outputs' in the top cell.
    # A completed row is now keyed by its contents, not a single empty
    # call. Select the exact factory independently of the settings suffix.
    (first,) = [
        i.cell
        for i in c.insts
        if i.cell.factory_name
        == "gdsfactory.routing._routed_row.add_fiber_single_first"
    ]
    assert first.key != 0
    assert "component" in first.settings
    assert len(first.labels()) == 1
    assert len(c.labels()) == 2
