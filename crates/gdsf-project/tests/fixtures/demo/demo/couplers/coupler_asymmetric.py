import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_s import bend_s
from gdsfactory.component_functions.tapers._helpers import core, profile
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="coupler-asymmetric")
def coupler_asymmetric(
    gap=0.234,
    dy=2.5,
    dx=10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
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
    return cf.coupler_asymmetric(
        gap=gap,
        dy=dy,
        dx=dx,
        cross_section=cross_section,
        bend_s="bend_s",
        straight="straight",
    )
