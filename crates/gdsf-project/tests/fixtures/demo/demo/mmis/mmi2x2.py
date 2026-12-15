import gdsfactory as gf
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.mmis._helpers import _mmi
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="mmi2x2")
def mmi2x2(
    width=0.0,
    width_taper=1.0,
    length_taper=10.0,
    length_mmi=5.5,
    width_mmi=2.5,
    gap_mmi=0.25,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    taper="taper",
    straight="straight",
):
    r"""Mmi 2x2.

    Args:
        width: input and output straight width.
        width_taper: interface between input straights and mmi region.
        length_taper: into the mmi region.
        length_mmi: in x direction.
        width_mmi: in y direction.
        gap_mmi: (width_taper + gap between tapered wg)/2.
        cross_section: spec.
        taper: taper function.
        straight: straight function.

    ```text
                   length_mmi
                    <------>
                    ________
                   |        |
                __/          \__
            o2  __            __  o3
                  \          /_ _ _ _
                  |         | _ _ _ _| gap_mmi
                __/          \__
            o1  __            __  o4
                  \          /
                   |________|
    ```

                 <->
            length_taper

    Notes:
        A 2x2 MMI: `o1`/`o2` west (lower, upper), `o3`/`o4` east (upper, lower).
    """
    return cf.mmi2x2(
        width=width,
        width_taper=width_taper,
        length_taper=length_taper,
        length_mmi=length_mmi,
        width_mmi=width_mmi,
        gap_mmi=gap_mmi,
        cross_section=cross_section,
        taper=taper,
        straight=straight,
    )
