"""Routes given by layer and route_width use the PDK's port cross-section."""

from __future__ import annotations

import pytest

import gdsfactory as gf


def _route(
    function: str,
    port1: gf.Port,
    port2: gf.Port,
    c: gf.Component,
    layer: tuple[int, int],
    route_width: float,
) -> None:
    if function == "route_single":
        gf.routing.route_single(c, port1, port2, layer=layer, route_width=route_width)
    else:
        gf.routing.route_bundle(
            c, [port1], [port2], layer=layer, route_width=route_width
        )


@pytest.mark.parametrize("function", ["route_single", "route_bundle"])
@pytest.mark.parametrize(
    ("cross_section", "layer", "route_width"),
    [("strip", (1, 0), 0.71), ("metal3", (49, 0), 7.1)],
    ids=["optical", "electrical"],
)
def test_route_layer_route_width_uses_pdk_cross_section(
    function: str, cross_section: str, layer: tuple[int, int], route_width: float
) -> None:
    """The route gets the PDK's radius and doesn't block the PDK's own profile.

    route_width differs from the port width, so the route is the first to use a
    profile of this width.
    """
    if function == "route_bundle":
        route_width += 0.02  # a profile that route_single has not registered
    c = gf.Component()
    if cross_section == "strip":
        a = c << gf.components.straight(cross_section="strip")
        b = c << gf.components.straight(cross_section="strip")
        port1, port2 = a.ports["o2"], b.ports["o1"]
    else:
        a = c << gf.components.pad()
        b = c << gf.components.pad()
        port1, port2 = a.ports["e3"], b.ports["e1"]
    b.move((300, 200))

    _route(function, port1, port2, c, layer, route_width)

    # Fails with CrossSectionNamingConflictError if the route registered a
    # profile of this width without the PDK's radii.
    xs = gf.get_cross_section(cross_section, width=route_width)
    assert xs.radius is not None
