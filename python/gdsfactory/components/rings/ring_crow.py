import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["ring_asymmetric", "ring_crow"]


@gf.cell(symbol="ring-closed")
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
    return cf.ring_asymmetric(
        radius=radius,
        length_x=length_x,
        length_y=length_y,
        straight=straight,
        bend=bend,
        cross_section=cross_section,
    )


@gf.cell(symbol="ring-double")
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
    return cf.ring_crow(
        gaps=gaps,
        radius=radius,
        bends=bends,
        ring_cross_sections=ring_cross_sections,
        length_x=length_x,
        lengths_y=lengths_y,
        input_straight_cross_section=input_straight_cross_section,
        output_straight_cross_section=output_straight_cross_section,
        cross_section=cross_section,
        ring_asymmetric="ring_asymmetric",
        straight="straight",
    )
