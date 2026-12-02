"""Routes with bend="wire_corner45": the current corner against the legacy one.

The legacy corner was a parallelogram with two acute 45 degree tips that
reached past its ports. In a route the tips were only covered when the
neighbouring element was a long straight of the same width. Elsewhere they
left min-width errors or notches in the merged metal.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import klayout.db as kdb
import numpy as np
import pytest

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.typings import CrossSectionSpec

Scenario = Literal["L", "Z", "U", "bundle", "pads"]
SCENARIOS: tuple[Scenario, ...] = ("L", "Z", "U", "bundle", "pads")
WIDTHS = (10.0, 2.0, 2.5)


@gf.cell
def _wire_corner45_legacy(
    cross_section: CrossSectionSpec = "metal_routing",
    radius: float = 10,
    width: float | None = None,
) -> Component:
    """The wire_corner45 polygon and ports before the acute tips were fixed."""
    if width:
        xs = gf.get_cross_section(cross_section, width=width)
    else:
        xs = gf.get_cross_section(cross_section)
    assert xs.width is not None and xs.layer is not None
    w = xs.width
    a = w / 2
    d = np.sqrt(2) * w
    c = Component()
    xpts = [0, radius + a, radius + a, -d]
    ypts = [-a, radius, radius + d, -a]
    c.add_polygon(list(zip(xpts, ypts, strict=True)), layer=xs.layer)
    for name, center, orientation in (
        ("e1", (0, 0), 180),
        ("e2", (radius, radius), 90),
    ):
        c.add_port(
            name=name,
            center=center,
            width=w,
            orientation=orientation,
            layer=xs.layer,
            cross_section=xs,
            port_type="electrical",
        )
    return c


BENDS: dict[str, str | Callable[..., Component]] = {
    "new": "wire_corner45",
    "legacy": _wire_corner45_legacy,
}


def _route(
    scenario: Scenario, bend: str | Callable[..., Component], width: float
) -> tuple[Component, int, int]:
    """Returns the component, the routed layer and the number of routes."""
    gf.gpdk.PDK.activate()
    c = gf.Component()
    xs = gf.get_cross_section("metal_routing", width=width)
    assert xs.layer is not None
    layer = gf.get_layer(xs.layer)

    def port(name: str, x: float, y: float, orientation: float) -> gf.Port:
        return gf.Port(
            name=name,
            center=(x, y),
            width=width,
            orientation=orientation,
            layer=layer,
            port_type="electrical",
        )

    kwargs = dict(bend=bend, cross_section=xs, port_type="electrical")
    n_routes = 1
    if scenario == "L":  # one corner
        gf.routing.route_single(
            c, port("a", 0, 0, 0), port("b", 200, 200, 270), **kwargs
        )
    elif scenario == "Z":  # two corners turning opposite ways
        gf.routing.route_single(
            c, port("a", 0, 0, 0), port("b", 200, 100, 180), **kwargs
        )
    elif scenario == "U":  # two corners turning the same way
        gf.routing.route_single(c, port("a", 0, 0, 0), port("b", 0, 100, 0), **kwargs)
    elif scenario == "bundle":
        n_routes = 3
        gf.routing.route_bundle(
            c,
            [port(f"a{i}", 0, 50 * i, 0) for i in range(n_routes)],
            [port(f"b{i}", 500 - 50 * i, 400, 270) for i in range(n_routes)],
            separation=20,
            raise_on_error=True,
            **kwargs,
        )
    elif scenario == "pads":  # corners next to the pad tapers, as in the docs
        pad_array = gf.components.pad_array
        top = c << pad_array(port_orientation=270, columns=1, centered_ports=False)
        bot = c << pad_array(port_orientation=90, columns=1, centered_ports=False)
        top.move((300, 300))
        gf.routing.route_bundle(
            c,
            top.ports["e11"],
            bot.ports["e11"],
            allow_width_mismatch=True,
            raise_on_error=True,
            **kwargs,
        )
    return c, layer, n_routes


def _metal(c: Component, layer: int) -> kdb.Region:
    return kdb.Region(c.begin_shapes_rec(layer)).merged()


def _violations(region: kdb.Region, width: float) -> dict[str, int]:
    threshold = round(width / gf.kcl.dbu) - 1
    return {
        "width": region.width_check(threshold).count(),
        "notch": region.notch_check(threshold).count(),
    }


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_route_wire_corner45_drc_clean(scenario: Scenario, width: float) -> None:
    """Routes with the new corner are continuous and min-width/notch clean."""
    c, layer, n_routes = _route(scenario, BENDS["new"], width)
    metal = _metal(c, layer)
    assert metal.count() == n_routes, "a route is broken or routes touch"
    assert _violations(metal, width) == {"width": 0, "notch": 0}


@pytest.mark.parametrize("width", WIDTHS)
def test_route_wire_corner45_bundle_spacing(width: float) -> None:
    """The larger corner footprint keeps the bundle separation."""
    c, layer, _ = _route("bundle", BENDS["new"], width)
    metal = _metal(c, layer)
    separation = round(20 / gf.kcl.dbu) - 1
    assert metal.space_check(separation).is_empty()


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_route_wire_corner45_new_vs_legacy(scenario: Scenario, width: float) -> None:
    """The new corner never adds violations compared to the legacy one."""
    new = _violations(_metal(*_route(scenario, BENDS["new"], width)[:2]), width)
    legacy = _violations(_metal(*_route(scenario, BENDS["legacy"], width)[:2]), width)
    assert all(new[k] <= legacy[k] for k in new), (new, legacy)


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("scenario", ["Z", "U", "pads"])
def test_route_wire_corner45_legacy_fails(scenario: Scenario, width: float) -> None:
    """Regression guard: these routes exposed the legacy acute tips."""
    c, layer, _ = _route(scenario, BENDS["legacy"], width)
    assert sum(_violations(_metal(c, layer), width).values()) > 0


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("scenario", ["L", "bundle"])
def test_route_wire_corner45_same_metal_as_legacy(
    scenario: Scenario, width: float
) -> None:
    """Where long straights covered the legacy tips, the metal is unchanged."""
    c_new, layer, _ = _route(scenario, BENDS["new"], width)
    c_old, _, _ = _route(scenario, BENDS["legacy"], width)
    assert (_metal(c_new, layer) ^ _metal(c_old, layer)).is_empty()
