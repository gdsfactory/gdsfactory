"""waveguides.straight: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import Annotated

import gdsfactory as gf

from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.xsections import metal_routing, strip


def straight(
    length: Annotated[float, gf.Range(1.0, 1000.0)] = 10.0,
    npoints=2,
    cross_section="strip",
    width=None,
    port_type=None,
):
    """Returns a Straight waveguide.

    Args:
        length: straight length (um).
        npoints: number of points.
        cross_section: specification (CrossSection, string or dict).
        width: width of the waveguide. If None, it will use the width of the cross_section.

    ```text
        o1  ──────────────── o2
                length
    ```

    Notes:
        A straight waveguide of `length` along +x, ports `o1` (west) and `o2`.
        At length 0 it draws nothing and keeps both ports at the origin, as
        gdsfactory9's does. `npoints` is the path's point count. A `width` overrides
        the cross-section's core width.
    """
    if width is not None:
        from gdsfactory.cross_section import with_width

        cross_section = with_width(gf.get_cross_section(cross_section), width)
    c = gf.Component("straight")
    if length == 0:
        c.add_port("o1", 0, 0, 180, cross_section, port_type=port_type)
        c.add_port("o2", 0, 0, 0, cross_section, port_type=port_type)
        c.info["length"] = 0.0
        return c
    gf.extrude(c, cross_section, geometry.straight_points(length, npoints))
    # The ports carry the cross-section's domain; a `port_type` overrides it.
    if port_type is not None:
        for name in ("o1", "o2"):
            c.set_port_type(name, port_type)
    c.info["length"] = length
    return c


def wire_straight(length=10.0, npoints=2, cross_section="metal_routing", width=None):
    """Returns a Straight waveguide.

    Args:
        length: straight length (um).
        npoints: number of points.
        cross_section: specification (CrossSection, string or dict).
        width: width of the waveguide. If None, it will use the width of the cross_section.

    ```text
        o1  ──────────────── o2
                length
    ```

    Notes:
        A straight metal wire of `length`, ports `e1` (west) and `e2`. `npoints`
        is the path's point count. A `width` overrides the cross-section's.
    """
    if width is not None:
        from gdsfactory.cross_section import with_width

        cross_section = with_width(gf.get_cross_section(cross_section), width)
    c = gf.Component("wire_straight")
    geometry.sweep(
        c,
        geometry.straight_points(length, npoints),
        cross_section,
        0,
        0,
        ports=("e1", "e2"),
        port_type="electrical",
    )
    return c


def straight_array(n=4, spacing=4.0, length=10.0, cross_section="strip", *, straight):
    """Array of straights connected with grating couplers.

    useful to align the 4 corners of the chip

    Args:
        n: number of straights.
        spacing: edge to edge straight spacing.
        length: straight length (um).
        cross_section: specification (CrossSection, string or dict).

    Notes:
        `n` parallel straights, `spacing` apart, ports named clockwise.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("straight_array")
    _, width = core(cross_section)
    wg = gf.get_cell(straight)(length=length, cross_section=cross_section)
    ports = [
        port for i in range(n) for port in (c << wg).movey(i * (spacing + width)).ports
    ]
    # The clockwise order names the ports, but gdsfactory9 **adds** them in the
    # per-straight order the references produce (a straight's west then east
    # port, straight by straight): `Ports` iteration follows insertion, and
    # `route_fiber_array` pairs its fanned-out fibers with the component's
    # ports in exactly that order, so re-adding clockwise would renumber
    # `grating_coupler_tree`'s grating ports against gdsfactory9's.
    named = {
        id(port): f"o{index + 1}"
        for index, (*_, port) in enumerate(
            geometry.clockwise([(p.x, p.y, p.angle, p) for p in ports])
        )
    }
    for port in ports:
        c.add_port(named[id(port)], port=port)
    return c


def straight_all_angle(
    length=10.0, npoints=2, cross_section="strip", width=0.0, *, straight
):
    """Returns a Straight waveguide with offgrid ports.

    Args:
        length: straight length (um).
        npoints: number of points.
        cross_section: specification (CrossSection, string or dict).
        width: width of the waveguide. If None, it will use the width of the cross_section.

    ```text
        o1  ──────────────── o2
                length
    ```

    Notes:
        gdsfactory9's `straight_all_angle`: the same straight, swept point by
        point (issue #29): its polygons and ports keep
        their exact coordinates, so a parent that places it off grid rounds
        them once. `npoints` is the path's point count and `width` overrides
        the cross-section's.
    """
    cross_section = gf.get_cross_section(cross_section)
    if width:
        cross_section = strip(width=width)
    c = gf.ComponentAllAngle("straight_all_angle")
    if length:
        geometry.sweep(
            c, geometry.straight_points(length, npoints), cross_section, 0, 0
        )
    else:
        c.add_port("o1", 0, 0, 180, cross_section)
        c.add_port("o2", 0, 0, 0, cross_section)
    c.info["length"] = length
    return c
