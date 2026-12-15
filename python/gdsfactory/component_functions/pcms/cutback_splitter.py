"""pcms.cutback_splitter: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.containers._helpers import _as_component
from gdsfactory.component_functions.pcms._helpers import _sequence

__all__ = ["cutback_splitter"]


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
    xs = gf.get_cross_section(cross_section)
    c = gf.Component("cutback_splitter")
    component_ref = _as_component(component)
    bend = gf.get_component(bend180, cross_section=xs)
    wg = gf.get_component(straight, length=straight_length or 20.0, cross_section=xs)
    symbols = {
        "A": (component_ref, port1, port2),
        "B": (component_ref, port3, port1),
        "D": (bend, "o1", "o2"),
        "C": (bend, "o2", "o1"),
        "-": (wg, "o1", "o2"),
        "_": (wg, "o2", "o1"),
    }
    sequence = ""
    for i in range(rows):
        sequence += "AB" * cols
        sequence += (
            ("C" if i % 2 == 0 else "D") if mirror else ("D" if i % 2 == 0 else "C")
        )
    sequence = sequence[:-1] + "-_"
    for i in range(rows):
        sequence += "AB" * cols
        sequence += "D" if (i + rows) % 2 == 0 else "C"
    return _sequence(c, sequence[:-1], symbols)
