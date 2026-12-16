"""rings.ring_crow: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import _coincide
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["ring_asymmetric", "ring_crow"]


def ring_asymmetric(
    radius: float = 10.0,
    length_x: float = 2.0,
    length_y: float = 4.0,
    straight: gt.ComponentSpecOrComponent = "straight",
    bend: gt.ComponentSpecOrComponent = "bend_circular",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """An asymmetric ring with straight waveguides between the bends.

    Args:
        radius: of the ring.
        length_x: horizontal straight length.
        length_y: vertical straight length.
        straight: straight component spec.
        bend: bend component spec.
        cross_section: cross_section spec.

    Notes:
        A racetrack closed from circular bends and straights of `length_x`
        (horizontal) and `length_y` (vertical), connected round from the bottom
        straight, which sits on the origin. No ports.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("ring_asymmetric")
    bend = gf.get_component(bend, radius=radius, cross_section=cross_section)
    across = gf.get_component(straight, length=length_x, cross_section=cross_section)
    up = gf.get_component(straight, length=length_y, cross_section=cross_section)
    first = c << across
    port = first["o2"]
    # Round the ring from the bottom straight: bend, up, bend, back across,
    # bend, down, bend.
    last = first
    for piece in (bend, up, bend, across, bend, up, bend):
        last = (c << piece).connect("o1", port)
        port = last["o2"]
    # The last bend ends on the first straight's input: record that net too
    # (a second connect on a reference already in place moves nothing).
    if _coincide(last["o2"], first["o1"]):
        last.connect("o2", first["o1"])
    return c


def ring_crow(
    gaps: tuple[float, ...] = (0.2, 0.2, 0.2, 0.2),
    radius: tuple[float, ...] = (10.0, 10.0, 10.0),
    bends: tuple[gt.ComponentSpecOrComponent, ...] | None = None,
    ring_cross_sections: tuple[gf.cross_section.CrossSectionSpec, ...] | None = None,
    length_x: float = 0.0,
    lengths_y: tuple[float, ...] = (0.0, 0.0, 0.0),
    input_straight_cross_section: gf.cross_section.CrossSectionSpec | None = None,
    output_straight_cross_section: gf.cross_section.CrossSectionSpec | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    ring_asymmetric: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Coupled ring resonators.

    Args:
        gaps: gap between rings.
        radius: for each ring.
        bends: bend spec for each ring.
        ring_cross_sections: cross_section spec for each ring.
        length_x: ring coupler length.
        lengths_y: vertical straight length.
        input_straight_cross_section: cross_section spec for input and output straight. Defaults to cross_section.
        output_straight_cross_section: cross_section spec for input and output straight. Defaults to cross_section.
        cross_section: cross_section spec for input and output straight.

         --==ct==-- gap[N-1]
          |      |
          sl     sr ring[N-1]
          |      |
         --==cb==-- gap[N-2]

             .
             .
             .

         --==ct==--
          |      |
          sl     sr lengths_y[1], ring[1]
          |      |
         --==cb==-- gap[1]

         --==ct==--
          |      |
          sl     sr lengths_y[0], ring[0]
          |      |
         --==cb==-- gap[0]

          length_x

    Notes:
        A coupled-resonator optical waveguide: three `ring_asymmetric`s stacked
        between an input bus (`o1`, `o2`, below) and an output bus (`o3`, `o4`,
        above), `gaps` apart. `radius` is the three rings' radii and `lengths_y`
        their vertical straights; the rings are on circular bends and
        `cross_section`.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("ring_crow")
    gaps = tuple(gaps)
    radii = tuple(radius)
    lengths_y = tuple(lengths_y)
    bends = bends or ("bend_circular",) * len(radii)
    ring_cross_sections = ring_cross_sections or (cross_section,) * len(radii)
    input_straight_cross_section = input_straight_cross_section or cross_section
    output_straight_cross_section = output_straight_cross_section or cross_section
    _, input_width = core(input_straight_cross_section)
    _, output_width = core(output_straight_cross_section)
    width = input_width
    bus = (
        c
        << gf.get_cell(straight)(
            length=2 * radii[0] + length_x, cross_section=input_straight_cross_section
        )
    ).movex(-radii[0])
    c.add_port("o1", port=bus["o1"])
    c.add_port("o2", port=bus["o2"])
    y = width / 2
    for gap, ring_radius, bend, ring_xs, length_y in zip(
        gaps, radii, bends, ring_cross_sections, lengths_y
    ):
        gap = gf.snap.snap_to_grid(gap / 2) * 2
        ring = gf.get_cell(ring_asymmetric)(
            radius=ring_radius,
            length_x=length_x,
            length_y=length_y,
            bend=bend,
            cross_section=ring_xs,
        )
        ring_width = gf.get_cross_section(ring_xs).width
        (c << ring).movey(y + gap + ring_width / 2)
        y += gap + ring_width + 2 * ring_radius + length_y
    out = c << gf.get_cell(straight)(
        length=2 * radii[-1] + length_x, cross_section=output_straight_cross_section
    )
    out.movey(y + gaps[-1] + output_width / 2).movex(-radii[-1])
    c.add_port("o3", port=out["o1"])
    c.add_port("o4", port=out["o2"])
    return c
