"""rings.ring_crow_couplers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import _coincide

__all__ = ["ring_crow_couplers"]


def ring_crow_couplers(
    radius: Sequence[float] = (10.0, 10.0, 10.0),
    bends: Sequence[gt.ComponentSpecOrComponent] | None = None,
    ring_cross_sections: Sequence[gf.cross_section.CrossSectionSpec] | None = None,
    couplers: Sequence[gt.ComponentSpecOrComponent] | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Coupled ring resonators with coupler components between gaps.

    Args:
        radius: for the bend and coupler.
        bends: bend specs.
        ring_cross_sections: cross_section for the ring.
        couplers: coupling component between rings and bus.
        cross_section:

    ```text
         --==ct==-- gap[N-1]   <------- couplers[N-1]
          |      |
          sl     sr ring[N-1]
          |      |
         --==cb==-- gap[N-2]   <------- couplers[N-2]
    ```

             .
             .
             .

    ```text
         --==ct==--
          |      |
          sl     sr lengths_y[1], ring[1]
          |      |
         --==cb==-- gap[1]
                                <------- couplers[1]
         --==ct==--
          |      |
          sl     sr lengths_y[0], ring[0]
          |      |
         --==cb==-- gap[0]      <------- couplers[0]
    ```

          length_x

    Notes:
        A coupled-resonator optical waveguide built from `couplers`: four of
        them stacked, each pair closed into a ring by four `bends` of the
        corresponding `radius` and `ring_cross_sections`. `o1`/`o2` are the lowest
        coupler's west and east ends, `o3`/`o4` the highest's.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("ring_crow_couplers")
    bends = bends or ("bend_circular",) * len(radius)
    ring_cross_sections = ring_cross_sections or (cross_section,) * len(radius)
    couplers = couplers or ("coupler",) * 4
    coupler_refs = [c << gf.get_component(cp) for cp in couplers]
    c.add_port("o1", port=coupler_refs[0]["o1"])
    c.add_port("o2", port=coupler_refs[0]["o4"])
    for index, (ring_radius, bend, ring_xs) in enumerate(
        zip(radius, bends, ring_cross_sections)
    ):
        bend_component = gf.get_component(
            bend, radius=ring_radius, cross_section=ring_xs
        )
        b1 = (c << bend_component).connect("o1", coupler_refs[index]["o3"])
        b2 = (c << bend_component).connect("o1", b1["o2"])
        coupler_refs[index + 1].connect("o4", b2["o2"])
        b3 = (c << bend_component).connect("o1", coupler_refs[index + 1]["o1"])
        b4 = (c << bend_component).connect("o1", b3["o2"])
        # The ring's last bend ends on this coupler's `o2`: record that net too
        # (a second connect on a reference already in place moves nothing).
        if _coincide(b4["o2"], coupler_refs[index]["o2"]):
            b4.connect("o2", coupler_refs[index]["o2"])
    c.add_port("o3", port=coupler_refs[-1]["o2"])
    c.add_port("o4", port=coupler_refs[-1]["o3"])
    return c
