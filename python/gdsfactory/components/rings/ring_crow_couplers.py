from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["ring_crow_couplers"]


@gf.cell(symbol="ring-double")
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
    return cf.ring_crow_couplers(
        radius=radius,
        bends=bends,
        ring_cross_sections=ring_cross_sections,
        couplers=couplers,
        cross_section=cross_section,
    )
