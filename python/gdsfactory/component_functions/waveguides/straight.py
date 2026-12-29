"""waveguides.straight: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import inspect
from typing import Annotated

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["straight", "straight_all_angle", "straight_array", "wire_straight"]


def _at_width(spec: gf.cross_section.CrossSectionSpec, width: float) -> gf.CrossSection:
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    name = spec.get("cross_section") if isinstance(spec, dict) else spec
    if isinstance(name, str):
        from gdsfactory.pdk import cross_section_factory

        factory = cross_section_factory(name)
        if factory is not None and "width" in inspect.signature(factory).parameters:
            # Pass width before realization: cladding can depend on it.
            return gf.get_cross_section(spec, width=width)
    # A callable with its defaults bound and the value of that call have
    # the same parameter identity. Both describe fixed auxiliary bands.
    return gf.cross_section.with_width(gf.get_cross_section(spec), width)


def straight(
    length: Annotated[float, "um"] = 10.0,
    npoints: int = 2,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    width: float | None = None,
    port_type: str | None = None,
) -> gf.Component:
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
        cross_section = _at_width(cross_section, width)
    c = gf.Component("straight")
    if length == 0:
        xs = gf.get_cross_section(cross_section)
        # As the ends of a drawn guide: o1 looks back along the profile.
        side = xs.is_asymmetric()
        c.add_port("o1", 0, 0, 180, xs, port_type=port_type, mirror=side)
        c.add_port("o2", 0, 0, 0, xs, port_type=port_type)
        c.info["length"] = 0.0
        return c
    gf.extrude(c, cross_section, geometry.straight_points(length, npoints))
    # The ports carry the cross-section's domain; a `port_type` overrides it.
    if port_type is not None:
        for name in ("o1", "o2"):
            c.set_port_type(name, port_type)
    c.info["length"] = length
    return c


def wire_straight(
    length: float = 10.0,
    npoints: int = 2,
    cross_section: gf.cross_section.CrossSectionSpec = "metal_routing",
    width: float | None = None,
) -> gf.Component:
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
        cross_section = _at_width(cross_section, width)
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


def straight_array(
    n: int = 4,
    spacing: float = 4.0,
    length: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
    # port, straight by straight). Preserve this iteration order for callers
    # that select ports by position, including fiber arrays.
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
    length: float = 10.0,
    npoints: int = 2,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    width: float | None = 0.0,
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
    cross_section = (
        _at_width(cross_section, width)
        if width
        else gf.get_cross_section(cross_section)
    )
    c = gf.ComponentAllAngle("straight_all_angle")
    if length:
        geometry.sweep(
            c, geometry.straight_points(length, npoints), cross_section, 0, 0
        )
    else:
        side = cross_section.is_asymmetric()
        c.add_port("o1", 0, 0, 180, cross_section, mirror=side)
        c.add_port("o2", 0, 0, 0, cross_section)
    c.info["length"] = length
    return c
