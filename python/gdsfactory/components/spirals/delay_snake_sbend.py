import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.bends.bend_s import bend_s
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="sbend")
def delay_snake_sbend(
    length=100.0,
    length1=0.0,
    length4=0.0,
    radius=5.0,
    waveguide_spacing=5.0,
    sbend_xsize=100.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    bend="bend_euler",
    sbend="bend_s",
):
    r"""Returns compact Snake with sbend in the middle.

    Input port faces west and output port faces east.

    Args:
        length: total length.
        length1: first straight section length in um.
        length4: fourth straight section length in um.
        radius: u bend radius in um.
        waveguide_spacing: waveguide pitch in um.
        sbend_xsize: sbend size.
        cross_section: cross_section spec.
        bend: bend spec.
        sbend: sbend spec.

    ```text
                         length1
         <----------------------------
               length2    spacing    |
                _______              |
               |        \            |
               |          \          | bend1 radius
               |            \sbend   |
          bend2|              \      |
               |                \    |
               |                  \__|
               |
               ---------------------->----------->
                   length3              length4
    ```

        We adjust length2 and length3

    Notes:
        A compact snake: a `bend_s` between two `bend_euler` 180s and four
        straights. gdsfactory9 takes the bend and sbend as components; here they
        are `bend_euler` and `bend_s`.
    """
    return cf.delay_snake_sbend(
        length=length,
        length1=length1,
        length4=length4,
        radius=radius,
        waveguide_spacing=waveguide_spacing,
        sbend_xsize=sbend_xsize,
        cross_section=cross_section,
        bend=bend,
        sbend=sbend,
        straight="straight",
    )
