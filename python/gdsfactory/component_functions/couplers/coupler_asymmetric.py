"""couplers.coupler_asymmetric: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.tapers._helpers import core, profile

__all__ = ["coupler_asymmetric"]


def coupler_asymmetric(
    gap: float = 0.234,
    dy: float = 2.5,
    dx: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    bend_s: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Bend coupled to straight waveguide.

    Args:
        gap: um.
        dy: port to port vertical spacing.
        dx: bend length in x direction.
        cross_section: spec.

    ```text
                        dx
                     |-----|
                      _____ o2
                     /         |
               _____/          |
         gap o1____________    |  dy
                            o3
    ```

    Notes:
        A straight above a mirrored `bend_s` that fans away from it: `o1` is the
        combined west end (both guides and the gap), `o2` the straight's west
        end, `o3` the bend's far end.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("coupler_asymmetric")
    layer, width = core(cross_section)
    wg = c << gf.get_cell(straight)(cross_section=cross_section)
    bend = c << gf.get_cell(bend_s)(
        size=(dx, dy - gap - width), cross_section=cross_section
    )
    y = (width + gap) / 2
    bend.mirror_y()
    bend.xmin = 0
    wg.xmin = 0
    bend.movey(-y)
    wg.movey(y)
    c.add_port("o1", 0, 0, 180, profile(cross_section, 2 * width + gap))
    c.add_port("o3", port=bend["o2"])
    c.add_port("o2", port=wg["o1"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
