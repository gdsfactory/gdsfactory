import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["cutback_splitter"]


@gf.cell
def cutback_splitter(
    component: gt.ComponentSpecOrComponent = "mmi1x2",
    cols: int = 4,
    rows: int = 5,
    port1: str = "o1",
    port2: str = "o2",
    port3: str = "o3",
    bend180: gt.ComponentSpecOrComponent = "bend_euler180",
    mirror: bool = False,
    straight: gt.ComponentSpecOrComponent = "straight",
    straight_length: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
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
