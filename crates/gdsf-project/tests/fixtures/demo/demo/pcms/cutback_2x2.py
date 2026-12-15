import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_circular import bend_circular180
from gdsfactory.component_functions.mmis.mmi2x2 import mmi2x2
from gdsfactory.component_functions.pcms._helpers import _sequence
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def bendu_double(
    component="mmi2x2",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    bend180="bend_circular180",
    port1="o1",
    port2="o2",
):
    """Returns double bend.

    Args:
        component: for cutback.
        cross_section: specification (CrossSection, string or dict).
        bend180: ubend.
        port1: name of first optical port.
        port2: name of second optical port.

    Notes:
        Two 180-degree `bend180`s: the first plain, the second with its radius
        reduced by `component`'s port separation and shifted up by it, so their
        far ports line up.
    """
    return cf.bendu_double(
        component=component,
        cross_section=cross_section,
        bend180=bend180,
        port1=port1,
        port2=port2,
    )


@gf.cell
def straight_double(
    component="mmi2x2",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    port1="o1",
    port2="o2",
    straight_length=None,
    straight="straight",
):
    """Returns double straight.

    Args:
        component: for cutback.
        cross_section: specification (CrossSection, string or dict).
        port1: name of first optical port.
        port2: name of second optical port.
        straight_length: length of straight.
        straight: straight spec.

    Notes:
        Two `straight`s, the second shifted by `component`'s port separation.
        `straight_length` unset means `2*radius`.
    """
    return cf.straight_double(
        component=component,
        cross_section=cross_section,
        port1=port1,
        port2=port2,
        straight_length=straight_length,
        straight=straight,
    )


@gf.cell
def cutback_2x2(
    component="mmi2x2",
    cols=4,
    rows=5,
    port1="o1",
    port2="o2",
    port3="o3",
    port4="o4",
    bend180="bend_circular180",
    mirror=False,
    straight_length=None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    straight="straight",
):
    """Returns a daisy chain of splitters for measuring their loss.

    Args:
        component: for cutback.
        cols: number of columns.
        rows: number of rows.
        port1: name of first optical port.
        port2: name of second optical port.
        port3: name of third optical port.
        port4: name of fourth optical port.
        bend180: ubend.
        mirror: Flips component. Useful when 'o2' is the port that you want to route to.
        straight_length: length of the straight section between cutbacks.
        cross_section: specification (CrossSection, string or dict).
        straight: straight spec.

    Notes:
        A daisy chain of `component` splitters, pairs joined by `bendu_double`
        and `straight_double`, for measuring loss.
    """
    return cf.cutback_2x2(
        component=component,
        cols=cols,
        rows=rows,
        port1=port1,
        port2=port2,
        port3=port3,
        port4=port4,
        bend180=bend180,
        mirror=mirror,
        straight_length=straight_length,
        cross_section=cross_section,
        straight=straight,
        bendu_double="bendu_double",
        straight_double="straight_double",
    )
