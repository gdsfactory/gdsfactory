"""pcms.cutback_component: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.containers._helpers import _as_component
from gdsfactory.component_functions.pcms._helpers import _sequence

__all__ = ["cutback_component", "cutback_component_mirror"]


def cutback_component(
    component: gt.ComponentSpecOrComponent = "taper_0p5_to_3_l36",
    cols: int = 4,
    rows: int = 5,
    port1: str = "o1",
    port2: str = "o2",
    bend180: gt.ComponentSpecOrComponent = "bend_euler180",
    mirror: bool = False,
    mirror1: bool = False,
    mirror2: bool = False,
    straight_length: float | None = None,
    straight_length_pair: float | None = None,
    straight: gt.ComponentSpecOrComponent = "straight",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    radius: float | None = None,
) -> gf.Component:
    """Returns a daisy chain of components for measuring their loss.

    Works only for components with 2 ports (input, output).

    Args:
        component: for cutback.
        cols: number of columns.
        rows: number of rows.
        port1: name of first optical port.
        port2: name of second optical port.
        bend180: ubend.
        mirror: Flips component. Useful when 'o2' is the port that you want to route to.
        mirror1: mirrors first component.
        mirror2: mirrors second component.
        straight_length: length of the straight section between cutbacks.
        straight_length_pair: length of the straight section between each component pair.
        straight: straight spec.
        cross_section: specification (CrossSection, string or dict).
        radius: radius for the bends. Defaults to cross_section radius.

    Notes:
        A daisy chain of `component` for measuring loss, joined by `bend180`
        and `straight`. `port1`/`port2` are the two component ports; `mirror1`/
        `mirror2` flip the first/second component (gdsfactory9's `!`), `mirror`
        flips the return rows. `straight_length` is the interconnect's length (the
        bend's diameter when unset), `straight_length_pair` inserts an extra
        straight between each component pair, and `radius` overrides the
        cross-section's.
    """
    xs = gf.get_cross_section(cross_section)
    c = gf.Component("cutback_component")
    component_ref = _as_component(component)
    bend180_ref = gf.get_component(bend180, cross_section=xs)
    radius = radius or 10.0
    if radius is None:
        raise ValueError("radius is required (the cross-section has none)")
    straight_length = radius * 2 if straight_length is None else straight_length
    wg = gf.get_component(straight, length=straight_length, cross_section=xs)
    symbols = {
        "A": (component_ref, port1, port2),
        "B": (component_ref, port2, port1),
        "D": (bend180_ref, "o1", "o2"),
        "C": (bend180_ref, "o2", "o1"),
        "-": (wg, "o1", "o2"),
        "_": (wg, "o2", "o1"),
    }
    if straight_length_pair:
        straight_pair = gf.get_component(
            straight, length=straight_length_pair, cross_section=xs
        )
        symbols["."] = (straight_pair, "o2", "o1")
    a = "!A" if mirror1 else "A"
    b = "!B" if mirror2 else "B"
    sequence = ""
    for i in range(rows):
        sequence += f"{a}.{b}" * cols if straight_length_pair else (a + b) * cols
        sequence += (
            ("C" if i % 2 == 0 else "D") if mirror else ("D" if i % 2 == 0 else "C")
        )
    sequence = sequence[:-1] + "-_"
    for i in range(rows):
        sequence += f"{a}.{b}" * cols if straight_length_pair else (a + b) * cols
        sequence += "D" if (i + rows) % 2 == 0 else "C"
    sequence = sequence[:-1]
    _sequence(c, sequence, symbols)
    c.info["components"] = 2 * sequence.count("A")
    return c


def cutback_component_mirror(
    cols: int = 4,
    rows: int = 5,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    cutback_component: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`cutback_component` with `mirror=True` (gdsfactory9's alias).

    Args:
        cols: number of columns.
        rows: number of rows.
        cross_section: specification (CrossSection, string or dict).
    """
    cross_section = gf.get_cross_section(cross_section)
    return gf.get_cell(cutback_component)(
        mirror=True, cols=cols, rows=rows, cross_section=cross_section
    )
