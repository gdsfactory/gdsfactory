import gdsfactory as gf
import gdsfactory.component_functions as cf
from gdsfactory.component_functions.mmis.mmi1x2_with_sbend import (
    mmi_widths,
)

__all__ = ["mmi1x2_with_sbend", "mmi_widths"]


@gf.cell(symbol="mmi1x2")
def mmi1x2_with_sbend(
    with_sbend: bool = True,
    s_bend: str = "bend_s",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns 1x2 splitter for Cband.

    <https://opg.optica.org/oe/fulltext.cfm?uri=oe-21-1-1310&id=248418>

    Args:
        with_sbend: add sbend.
        s_bend: S-bend spec.
        cross_section: spec.

    Notes:
        A 1x2 splitter with a cubic width profile and optional S-bends, as
        gdsfactory9's `mmi1x2_with_sbend`.
    """
    return cf.mmi1x2_with_sbend(
        with_sbend=with_sbend,
        s_bend=s_bend,
        cross_section=cross_section,
        straight="straight",
    )
