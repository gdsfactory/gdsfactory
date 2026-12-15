import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "cutback_bend",
    "cutback_bend180",
    "cutback_bend180circular",
    "cutback_bend90",
    "cutback_bend90circular",
    "staircase",
]


@gf.cell
def staircase(
    component: gt.ComponentSpecOrComponent = "bend_euler",
    straight: gt.ComponentSpecOrComponent = "straight",
    length_v: float = 5.0,
    length_h: float = 5.0,
    rows: int = 4,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns staircase.

    Args:
        component: bend spec.
        straight: straight spec.
        length_v: vertical length.
        length_h: vertical length.
        rows: number of rows.
        cross_section:

    Notes:
        A staircase of `rows` steps: straight across, bend up, straight up,
        bend back, ending across, from `component` and `straight` specs.
    """
    return cf.staircase(
        component=component,
        straight=straight,
        length_v=length_v,
        length_h=length_h,
        rows=rows,
        cross_section=cross_section,
    )


@gf.cell
def cutback_bend(
    component: gt.ComponentSpecOrComponent = "bend_euler",
    straight: gt.ComponentSpecOrComponent = "straight",
    straight_length: float = 5.0,
    rows: int = 6,
    cols: int = 5,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """We recommend using cutback_bend90 instead for a smaller footprint.

    Args:
        component: bend spec.
        straight: straight spec.
        straight_length: in um.
        rows: number of rows.
        cols: number of cols.
        cross_section:

        this is a column
            _
          _|
        _|

        _ this is a row

    Notes:
        A cutback of `component` bends and `straight`s in a meandering column,
        for measuring bend loss.
    """
    return cf.cutback_bend(
        component=component,
        straight=straight,
        straight_length=straight_length,
        rows=rows,
        cols=cols,
        cross_section=cross_section,
    )


@gf.cell
def cutback_bend90(
    component: gt.ComponentSpecOrComponent = "bend_euler",
    straight: gt.ComponentSpecOrComponent = "straight",
    straight_length: float = 5.0,
    rows: int = 6,
    cols: int = 6,
    spacing: int = 5,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns bend90 cutback.

    Args:
        component: bend spec.
        straight: straight spec.
        straight_length: in um.
        rows: number of rows.
        cols: number of cols.
        spacing: in um.
        cross_section:

           _
        |_| |

    Notes:
        A cutback of 90-degree `component` bends: staircases joined by
        `straight`s.
    """
    return cf.cutback_bend90(
        component=component,
        straight=straight,
        straight_length=straight_length,
        rows=rows,
        cols=cols,
        spacing=spacing,
        cross_section=cross_section,
    )


@gf.cell
def cutback_bend180(
    component: gt.ComponentSpecOrComponent = "bend_euler180",
    straight: gt.ComponentSpecOrComponent = "straight",
    straight_length: float = 5.0,
    rows: int = 6,
    cols: int = 6,
    spacing: float = 3.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns cutback to measure u bend loss.

    Args:
        component: bend spec.
        straight: straight spec.
        straight_length: in um.
        rows: number of rows.
        cols: number of cols.
        spacing: in um.
        cross_section:

          _
        _| |_  this is a row

        _ this is a column

    Notes:
        A cutback of 180-degree `component` bends: rows of U-turns joined by
        `straight`s.
    """
    return cf.cutback_bend180(
        component=component,
        straight=straight,
        straight_length=straight_length,
        rows=rows,
        cols=cols,
        spacing=spacing,
        cross_section=cross_section,
    )


@gf.cell
def cutback_bend90circular(
    straight_length: float = 5.0,
    rows: int = 6,
    cols: int = 6,
    spacing: float = 5,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """`cutback_bend90` of circular bends.

    Args:
        straight_length: in um.
        rows: number of rows.
        cols: number of cols.
        spacing: in um.
        cross_section:

           _
        |_| |
    """
    return cf.cutback_bend90circular(
        straight_length=straight_length,
        rows=rows,
        cols=cols,
        spacing=spacing,
        cross_section=cross_section,
        bend_circular="bend_circular",
    )


@gf.cell
def cutback_bend180circular(
    straight_length: float = 5.0,
    rows: int = 6,
    cols: int = 6,
    spacing: float = 3.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """`cutback_bend180` of circular 180-degree bends.

    Args:
        straight_length: in um.
        rows: number of rows.
        cols: number of cols.
        spacing: in um.
        cross_section:

          _
        _| |_  this is a row

        _ this is a column
    """
    return cf.cutback_bend180circular(
        straight_length=straight_length,
        rows=rows,
        cols=cols,
        spacing=spacing,
        cross_section=cross_section,
        bend_circular180="bend_circular180",
    )
