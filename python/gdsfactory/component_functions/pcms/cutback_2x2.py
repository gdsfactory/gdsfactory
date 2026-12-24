"""pcms.cutback_2x2: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections import Counter

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import _coincide
from gdsfactory.component_functions.containers._helpers import _as_component
from gdsfactory.component_functions.pcms._helpers import _sequence

__all__ = ["bendu_double", "cutback_2x2", "straight_double"]


def bendu_double(
    component: gt.ComponentSpecOrComponent = "mmi2x2",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    bend180: str = "bend_circular180",
    port1: str = "o1",
    port2: str = "o2",
) -> gf.Component:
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
    xs = gf.get_cross_section(cross_section)
    component_ref = _as_component(component)
    c = gf.Component("bendu_double")
    offset = component_ref.ports[port1].y - component_ref.ports[port2].y
    bend = c << gf.get_component(bend180, cross_section=xs)
    radius = abs(bend["o2"].y - bend["o1"].y) / 2
    bend2 = c << gf.get_component(bend180, radius=radius - offset, cross_section=xs)
    bend2.move((0.0, offset))
    c.add_port("o1", port=bend["o1"])
    c.add_port("o2", port=bend2["o1"])
    c.add_port("o3", port=bend2["o2"])
    c.add_port("o4", port=bend["o2"])
    return c


def straight_double(
    component: gt.ComponentSpecOrComponent = "mmi2x2",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    port1: str = "o1",
    port2: str = "o2",
    straight_length: float | None = None,
    straight: gt.ComponentSpecOrComponent = "straight",
) -> gf.Component:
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
    xs = gf.get_cross_section(cross_section)
    component_ref = _as_component(component)
    c = gf.Component("straight_double")
    length = 20.0 if straight_length is None else straight_length
    base = c << gf.get_component(straight, length=length, cross_section=xs)
    shifted = c << gf.get_component(straight, length=length, cross_section=xs)
    shifted.move((0.0, -component_ref.ports[port1].y + component_ref.ports[port2].y))
    c.add_port("o1", port=base["o1"])
    c.add_port("o2", port=shifted["o1"])
    c.add_port("o3", port=shifted["o2"])
    c.add_port("o4", port=base["o2"])
    return c


def cutback_2x2(
    component: gt.ComponentSpecOrComponent = "mmi2x2",
    cols: int = 4,
    rows: int = 5,
    port1: str = "o1",
    port2: str = "o2",
    port3: str = "o3",
    port4: str = "o4",
    bend180: gt.ComponentSpecOrComponent = "bend_circular180",
    mirror: bool = False,
    straight_length: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    straight: gt.ComponentSpecOrComponent = "straight",
    *,
    bendu_double: gt.ComponentSpecOrComponent,
    straight_double: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("cutback_2x2")
    component_ref = _as_component(component)
    bend = gf.get_cell(bendu_double)(
        component=component_ref,
        cross_section=cross_section,
        bend180=bend180,
        port1=port1,
        port2=port2,
    )
    wg = gf.get_cell(straight_double)(
        component=component_ref,
        cross_section=cross_section,
        straight_length=straight_length,
        port1=port1,
        port2=port2,
        straight=straight,
    )
    symbols = {
        "A": (component_ref, port1, port3),
        "B": (component_ref, port4, port2),
        "D": (bend, "o2", "o3"),
        "C": (bend, "o4", "o1"),
        "-": (wg, "o1", "o3"),
        "_": (wg, "o2", "o4"),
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
    sequence = sequence[:-1]
    n = cols * rows * 2
    # The ports are named here, so the sequence adds none.
    _sequence(c, sequence, symbols, add_ports=False)
    # The sequence joins each pair of neighbours by one port; the other rail of
    # the pair meets there too, and gdsfactory finds that net by geometry. It is
    # recorded the way `ring_double` records its closing connect: the ports
    # already coincide, so nothing moves.
    named = Counter()
    placed = []
    for symbol in sequence:
        named[symbol] += 1
        placed.append((symbol, c.insts[f"{symbol}{named[symbol]}"]))
    for (before, previous), (symbol, ref) in zip(placed, placed[1:]):
        # The pair the chain already connected: this one's in port, that one's out port.
        chained = (symbols[symbol][1], symbols[before][2])
        for p in ref.ports:
            for q in previous.ports:
                if (p.name, q.name) == chained:
                    continue
                if _coincide(p, q) and round((p.angle - q.angle) % 360) == 180:
                    ref.connect(p.name, q)
    c.add_port(port1, port=c.insts["A1"].ports["o1"])
    c.add_port(port2, port=c.insts["A1"].ports["o2"])
    c.add_port(port3, port=c.insts[f"B{n}"].ports["o2"])
    c.add_port(port4, port=c.insts[f"B{n}"].ports["o1"])
    c.info["components"] = 2 * n
    return c
