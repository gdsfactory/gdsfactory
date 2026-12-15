import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions import _numerics
from gdsfactory.component_functions._geometry import straight_points, sweep_varying
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.mmis.mmi1x2_with_sbend import _mmi_widths
from gdsfactory.component_functions.mmis.mmi1x2_with_sbend import mmi_widths


@gf.cell(symbol="mmi1x2")
def mmi1x2_with_sbend(
    with_sbend=True,
    s_bend="bend_s",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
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
