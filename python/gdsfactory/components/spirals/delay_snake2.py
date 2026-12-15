import gdsfactory as gf
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.bends.bend_euler import bend_euler180
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="sbend")
def delay_snake2(
    length=1600.0,
    length0=0.0,
    length2=0.0,
    n=2,
    cross_section: gf.cross_section.CrossSectionSpec = None,
    width=None,
    bend180="bend_euler180",
):
    """Returns Snake with a starting straight and 180 bends.

    Input faces west output faces east.

    Args:
        length: total length.
        length0: start length.
        length2: end length.
        n: number of loops.
        cross_section: cross_section spec.
        width: width of the waveguide. If None, it will use the width of the cross_section.
        bend180: ubend spec.

       | length0 | length1 |

    ```text
                 >---------|
                           | bend180.length
       |-------------------|
       |
       |------------------->------- |
                            length2
       |   delta_length    |        |
    ```

    Notes:
        A snake of `n` loops starting and ending with a straight, total length
        `length`. gdsfactory9 takes the 180 bend as a spec; here it is the demo's
        `bend_euler180`.
    """
    return cf.delay_snake2(
        length=length,
        length0=length0,
        length2=length2,
        n=n,
        cross_section=cross_section,
        width=width,
        bend180=bend180,
        straight="straight",
    )
