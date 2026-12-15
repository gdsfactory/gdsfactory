"""pcms.cutback_bend: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.pcms._helpers import _sequence

__all__ = [
    "cutback_bend",
    "cutback_bend180",
    "cutback_bend180circular",
    "cutback_bend90",
    "cutback_bend90circular",
    "staircase",
]


def _bend_size(bend: gf.Component) -> float:
    """gdsfactory9's `_get_bend_size`: the larger span between a bend's first
    two ports."""
    p1, p2 = bend.ports[0], bend.ports[1]
    return max(abs(p2.x - p1.x), abs(p2.y - p1.y))


def _bend(
    component: gt.ComponentSpecOrComponent,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    """A bend spec resolved on `cross_section`, or a built bend as-is."""
    if isinstance(component, gf.Component):
        return component
    return gf.get_component(component, cross_section=cross_section)


def _straight(
    straight: gt.ComponentSpecOrComponent,
    length: float,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    """A straight spec resolved at `length` on `cross_section`, or as-is."""
    if isinstance(straight, gf.Component):
        return straight
    return gf.get_component(straight, length=length, cross_section=cross_section)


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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("staircase")
    bend = _bend(component, cross_section)
    symbols = {
        "A": (bend, "o1", "o2"),
        "B": (bend, "o2", "o1"),
        "-": (_straight(straight, length_h, cross_section), "o1", "o2"),
        "|": (_straight(straight, length_v, cross_section), "o1", "o2"),
    }
    return _sequence(c, "-A|B" * rows + "-", symbols)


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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("cutback_bend")
    bend = _bend(component, cross_section)
    symbols = {
        "A": (bend, "o1", "o2"),
        "B": (bend, "o2", "o1"),
        "S": (_straight(straight, straight_length, cross_section), "o1", "o2"),
    }
    sequence = "".join(
        "ASBS" * rows + ("ASAS" if i % 2 == 0 else "BSBS") for i in range(cols)
    )[:-4]
    return _sequence(c, sequence, symbols, start_orientation=90)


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
    cross_section = gf.get_cross_section(cross_section)
    return _cutback_bend90(
        "cutback_bend90",
        _bend(component, cross_section),
        straight,
        straight_length,
        rows,
        cols,
        spacing,
        cross_section,
    )


def _cutback_bend90(
    name: str,
    bend: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
    straight_length: float,
    rows: int,
    cols: int,
    spacing: float,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    c = gf.Component(name)
    across = _straight(straight, straight_length, cross_section)
    up = _straight(
        straight, 2 * _bend_size(bend) + spacing + straight_length, cross_section
    )
    symbols = {
        "A": (bend, "o1", "o2"),
        "B": (bend, "o2", "o1"),
        "-": (across, "o1", "o2"),
        "|": (up, "o1", "o2"),
    }
    sequence = "".join(
        ("A-A-B-B-" if i % 2 == 0 else "B-B-A-A-") * rows + "|" for i in range(cols)
    )[:-1]
    return _sequence(c, sequence, symbols)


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
    cross_section = gf.get_cross_section(cross_section)
    return _cutback_bend180(
        "cutback_bend180",
        _bend(component, cross_section),
        straight,
        straight_length,
        rows,
        cols,
        spacing,
        cross_section,
    )


def _cutback_bend180(
    name: str,
    bend: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
    straight_length: float,
    rows: int,
    cols: int,
    spacing: float,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    c = gf.Component(name)
    across = _straight(straight, straight_length, cross_section)
    up = _straight(straight, 2 * bend.xsize + straight_length + spacing, cross_section)
    symbols = {
        "D": (bend, "o1", "o2"),
        "C": (bend, "o2", "o1"),
        "-": (across, "o1", "o2"),
        "|": (up, "o1", "o2"),
    }
    sequence = "".join(
        ("D-C-" if i % 2 == 0 else "C-D-") * rows + "|" for i in range(cols)
    )[:-1]
    return _sequence(c, sequence, symbols)


def cutback_bend90circular(
    straight_length: float = 5.0,
    rows: int = 6,
    cols: int = 6,
    spacing: float = 5,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    bend_circular: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    return _cutback_bend90(
        "cutback_bend90circular",
        gf.get_cell(bend_circular)(cross_section=cross_section),
        "straight",
        straight_length,
        rows,
        cols,
        spacing,
        cross_section,
    )


def cutback_bend180circular(
    straight_length: float = 5.0,
    rows: int = 6,
    cols: int = 6,
    spacing: float = 3.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    bend_circular180: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    return _cutback_bend180(
        "cutback_bend180circular",
        gf.get_cell(bend_circular180)(cross_section=cross_section),
        "straight",
        straight_length,
        rows,
        cols,
        spacing,
        cross_section,
    )
