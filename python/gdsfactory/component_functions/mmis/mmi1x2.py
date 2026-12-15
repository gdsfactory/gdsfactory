"""mmis.mmi1x2: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.mmis._helpers import _mmi

__all__ = ["mmi1x2"]


def mmi1x2(
    width: float | None = 0.0,
    width_taper: float = 1.0,
    length_taper: float = 10.0,
    length_mmi: float = 5.5,
    width_mmi: float = 2.5,
    gap_mmi: float = 0.25,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    taper: gt.ComponentSpecOrComponent = "taper",
    straight: gt.ComponentSpecOrComponent = "straight",
) -> gf.Component:
    r"""1x2 MultiMode Interferometer (MMI).

    Args:
        width: input and output straight width. Defaults to cross_section width.
        width_taper: interface between input straights and mmi region.
        length_taper: into the mmi region.
        length_mmi: in x direction.
        width_mmi: in y direction.
        gap_mmi: gap between tapered wg.
        cross_section: specification (CrossSection, string or dict).
        taper: taper function.
        straight: straight function.

    ```text
               length_mmi
                <------>
                ________
               |        |
               |         \__
               |          __  o2
            __/          /_ _ _ _
         o1 __          | _ _ _ _| gap_mmi
              \          \__
               |          __  o3
               |         /
               |________|
    ```

             <->
        length_taper

    Notes:
        A 1x2 MMI: `o1` west on y=0, `o2`/`o3` east at +/-(gap_mmi + width_taper)/2.
        `width` 0 means the cross-section's width.
    """
    cross_section = gf.get_cross_section(cross_section)
    a = snap2(gap_mmi) / 2 + width_taper / 2
    return _mmi(
        "mmi1x2",
        [0.0],
        [a, -a],
        width,
        width_taper,
        length_taper,
        length_mmi,
        width_mmi,
        cross_section,
        taper,
        straight,
    )
