"""couplers.coupler90: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import band_aperture
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["coupler90", "coupler90circular"]


def coupler90(
    gap: float = 0.2,
    radius: float | None = 10.0,
    length_straight: float | None = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_bend: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    straight: gt.ComponentSpecOrComponent = "straight",
    *,
    _bend_euler: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Straight coupled to a bend.

    Args:
        gap: um.
        radius: um.
        length_straight: optional length of the straight waveguide.
        cross_section: cross_section spec.
        cross_section_bend: optional bend cross_section spec.
        bend: bend spec.
        straight: for straight.

    ```text
            o3
             |
            /
           /
       o2_/
       o1___o4
    ```

    Notes:
        A straight along y=0 with a 90-degree bend above it, `gap` apart:
        `o1`/`o2` west (straight, bend), `o3` the bend's north end, `o4` the
        straight's east end. `length_straight` 0 means the bend's width;
        `cross_section_bend` is the bend's profile (the straight keeps
        `cross_section`), a band beyond its core surfacing as `e1`/`e2`.

        `bend` is the bend cell, as gdsfactory9's: the default is this SDK's Euler
        bend, and a caller may hand a resolved bend component (cspdk's `ring_single`
        passes a `p=0` one) so the coupler is drawn in that cell's geometry.
    """
    cross_section = gf.get_cross_section(cross_section)
    cross_section_bend = gf.get_cross_section(cross_section_bend)

    if isinstance(bend, str) and bend == "bend_euler":
        bend = gf.get_cell(_bend_euler)(
            radius=radius, cross_section=cross_section_bend, bands=True
        )
    else:
        bend = gf.get_component(bend, radius=radius, cross_section=cross_section_bend)
    # The bend is a referenced child, as gdsfactory's is.
    return _coupler90(
        "coupler90",
        bend,
        gap,
        length_straight,
        cross_section,
        cross_section_bend=cross_section_bend,
        straight=straight,
    )


def coupler90circular(
    gap: float = 0.2,
    radius: float = 10.0,
    length_straight: float = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_bend: gf.cross_section.CrossSectionSpec = "strip",
    *,
    bend_circular: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`coupler90` with a circular bend.

    Args:
        gap: um.
        radius: um.
        length_straight: optional length of the straight waveguide.
        cross_section: cross_section spec.
        cross_section_bend: optional bend cross_section spec.

    ```text
            o3
             |
            /
           /
       o2_/
       o1___o4
    ```
    """
    cross_section = gf.get_cross_section(cross_section)
    cross_section_bend = gf.get_cross_section(cross_section_bend)
    return _coupler90(
        "coupler90circular",
        gf.get_cell(bend_circular)(radius=radius, cross_section=cross_section_bend),
        gap,
        length_straight,
        cross_section,
        cross_section_bend=cross_section_bend,
        straight=straight,
    )


def _band_ports(
    cross_section: gf.cross_section.CrossSectionSpec,
) -> dict[int, tuple[str, str]]:
    """The `extra_ports` for every band outside a profile's core group, named
    `e1`/`e2`, `e3`/`e4`, … — given explicitly, as `extrude` requires."""
    non_core = (
        index
        for index in range(len(cross_section.bands()))
        if index not in cross_section.core_bands
    )
    return {
        index: (f"e{2 * j + 1}", f"e{2 * j + 2}") for j, index in enumerate(non_core)
    }


def _coupler90_extruded(
    name: str,
    points: Sequence[tuple[float, float]],
    gap: float,
    length_straight: float,
    cross_section: gf.cross_section.CrossSectionSpec,
    cross_section_bend: gf.cross_section.CrossSectionSpec,
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A straight along y=0 with the Euler `points` above it, `gap` apart,
    extruded with `cross_section_bend` (a band beyond its core becomes a port).
    `gdsfactory.extrude` reproduces the Euler bend exactly, so the bend is not a
    referenced child."""
    c = gf.Component(name)
    _, width = core(cross_section)
    gf.extrude(
        c,
        cross_section_bend,
        [(x, y + gap + width) for x, y in points],
        ports=("o2", "o3"),
        extra_ports=_band_ports(cross_section_bend),
    )
    length_straight = length_straight or c.ports["o3"].x - c.ports["o2"].x
    wg = c << gf.get_cell(straight)(length=length_straight, cross_section=cross_section)
    c.add_port("o1", port=wg["o1"])
    c.add_port("o4", port=wg["o2"])
    return c


def _add_band_ports(
    component: gf.Component,
    start_port: gf.Port,
    end_port: gf.Port,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> None:
    """Surface every band outside `cross_section`'s core group as `e1`/`e2`, …
    at the bend's start and end ports (matching `geometry.sweep`).

    Only `_bend_euler(..., bands=True)` creates those ports on the bend cell
    itself; any other bend (such as `bend_circular`, `bend_topic`, or a
    `partial(bend_euler, ...)`) carries only its optical ports, so `coupler90`
    places the non-core band ports from `cross_section` directly.
    """
    bands = cross_section.bands()
    r0 = math.radians(start_port.angle + 180)
    r1 = math.radians(end_port.angle)
    for index, (first, last) in _band_ports(cross_section).items():
        layer, low, high = bands[index]
        if high <= low:
            continue
        offset = (low + high) / 2
        profile = band_aperture(layer, low, high)
        component.add_port(
            first,
            start_port.x + math.sin(r0) * offset,
            start_port.y - math.cos(r0) * offset,
            start_port.angle,
            profile,
        )
        component.add_port(
            last,
            end_port.x + math.sin(r1) * offset,
            end_port.y - math.cos(r1) * offset,
            end_port.angle,
            profile,
        )


def _align_input(bend: gf.Instance) -> None:
    """Set the input at the origin, facing west, in the coupler's frame."""
    # A modified Hermite bend starts at (radius, 0) facing south.
    # Measure the straight run only after aligning the actual entrance.
    port = bend["o1"]
    if port.angle != 180:
        bend.rotate(180 - port.angle)
    if bend["o1"].center != (0, 0):
        bend.move(bend["o1"].center, (0, 0))


def _coupler90(
    name: str,
    bend: gt.ComponentSpecOrComponent,
    gap: float,
    length_straight: float,
    cross_section: gf.cross_section.CrossSectionSpec,
    cross_section_bend: gf.cross_section.CrossSectionSpec | None = None,
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A straight along y=0 with `bend` above it, `gap` apart, the bend a
    referenced child (for one `gdsfactory.extrude` does not reproduce point for
    point)."""
    c = gf.Component(name)
    _, width = core(cross_section)
    bend = c << bend
    _align_input(bend)
    # By default the straight is as long as the bend is wide.
    length_straight = length_straight or bend["o2"].x - bend["o1"].x
    wg = c << gf.get_cell(straight)(length=length_straight, cross_section=cross_section)
    bend.movey(gap + (width + bend["o1"].width) / 2)
    c.add_port("o1", port=wg["o1"])
    c.add_port("o4", port=wg["o2"])
    c.add_port("o2", port=bend["o1"])
    c.add_port("o3", port=bend["o2"])
    # A band beyond the bend profile's core surfaces as `e1`/`e2`, ….
    electrical = [port for port in bend.ports if port.name.startswith("e")]
    if electrical:
        for port in electrical:
            c.add_port(port.name, port=port)
    elif cross_section_bend is not None:
        _add_band_ports(c, bend["o1"], bend["o2"], cross_section_bend)
    return c
