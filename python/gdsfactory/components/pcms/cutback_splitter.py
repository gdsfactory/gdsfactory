import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_euler import bend_euler180
from gdsfactory.component_functions.mmis.mmi1x2 import mmi1x2
from gdsfactory.component_functions.pcms._helpers import _sequence
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def cutback_splitter(
    component="mmi1x2",
    cols=4,
    rows=5,
    port1="o1",
    port2="o2",
    port3="o3",
    bend180="bend_euler180",
    mirror=False,
    straight="straight",
    straight_length=None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Returns a daisy chain of splitters for measuring their loss.

    Args:
        component: for cutback.
        cols: number of columns.
        rows: number of rows.
        port1: name of first optical port.
        port2: name of second optical port.
        port3: name of third optical port.
        bend180: ubend.
        mirror: Flips component. Useful when 'o2' is the port that you want to route to.
        straight: waveguide spec to connect both sides.
        straight_length: length of the straight section between cutbacks.
        cross_section: specification (CrossSection, string or dict).

    Notes:
        A cutback of `component` splitters, each one's upper output into the
        next one's lower output, `cols` pairs a row, rows joined by `bend180`
        U-turns, two halves joined by `straight`s (`straight_length` unset means
        twice the profile's radius).
    """
    return cf.cutback_splitter(
        component=component,
        cols=cols,
        rows=rows,
        port1=port1,
        port2=port2,
        port3=port3,
        bend180=bend180,
        mirror=mirror,
        straight=straight,
        straight_length=straight_length,
        cross_section=cross_section,
    )
