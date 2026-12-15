"""spirals.spiral: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip


def spiral(
    length=100.0,
    cross_section="strip",
    spacing=3.0,
    n_loops=6,
    bend="bend_euler",
    straight="straight",
):
    """Returns a spiral double (spiral in, and then out).

    Args:
        length: length of the spiral straight section.
        cross_section: cross_section component.
        spacing: spacing between the spiral loops.
        n_loops: number of loops.
        bend: bend component.
        straight: straight component.

    Notes:
        A rectangular spiral of `bend` corners and straights, `spacing`
        apart, with `n_loops` loops.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("spiral")
    b = gf.get_cell(bend)(cross_section=cross_section)
    bend_length = b.info["length"]
    o1 = b.ports["o1"]
    o2 = b.ports["o2"]
    dx = abs(o2.x - o1.x)
    dy = abs(o2.y - o1.y)
    if dx != dy:
        raise ValueError(f"bend component must have dx == dy (got {dx}, {dy})")
    radius = dx
    _length = length
    total_length = 0
    b_inners = [c << b for _ in range(4)]
    b_inners[0].mirror()
    b_inners[1].connect("o1", b_inners[0], "o2")
    b_inners[2].connect("o1", b_inners[1], "o2")
    s_space = (
        c << gf.get_component(straight, length=spacing, cross_section=cross_section)
    ).connect("o1", b_inners[2], "o2")
    b_inners[3].connect("o1", s_space, "o2")
    l0_2 = (
        c
        << gf.get_component(
            straight, length=_length + 2 * radius + spacing, cross_section=cross_section
        )
    ).connect("o1", b_inners[3], "o2")
    p2 = l0_2["o2"]
    total_length += 4 * bend_length + spacing + _length + 2 * radius + spacing
    if length > 0:
        l0_1 = (
            c << gf.get_component(straight, length=_length, cross_section=cross_section)
        ).connect("o1", b_inners[0], "o1")
        p1 = l0_1["o2"]
        total_length += _length
    else:
        p1 = b_inners[0]["o1"]
    for i in range(n_loops // 2):
        bends = [c << b for _ in range(8)]
        bends[0].connect("o1", p1)
        bends[1].connect("o1", p2)
        v1 = (
            c
            << gf.get_component(
                straight, length=spacing * (1 + 4 * i), cross_section=cross_section
            )
        ).connect("o1", bends[0], "o2")
        v2 = (
            c
            << gf.get_component(
                straight, length=spacing * (3 + 4 * i), cross_section=cross_section
            )
        ).connect("o1", bends[1], "o2")
        bends[2].connect("o1", v1, "o2")
        bends[3].connect("o1", v2, "o2")
        h1 = (
            c
            << gf.get_component(
                straight,
                length=_length + 2 * radius + spacing * (1 + 4 * i),
                cross_section=cross_section,
            )
        ).connect("o1", bends[2], "o2")
        h2 = (
            c
            << gf.get_component(
                straight,
                length=_length + 2 * radius + spacing * (3 + 4 * i),
                cross_section=cross_section,
            )
        ).connect("o1", bends[3], "o2")
        bends[4].connect("o1", h1, "o2")
        bends[5].connect("o1", h2, "o2")
        v3 = (
            c
            << gf.get_component(
                straight, length=spacing * (3 + 4 * i), cross_section=cross_section
            )
        ).connect("o1", bends[4], "o2")
        v4 = (
            c
            << gf.get_component(
                straight, length=spacing * (5 + 4 * i), cross_section=cross_section
            )
        ).connect("o1", bends[5], "o2")
        bends[6].connect("o1", v3, "o2")
        bends[7].connect("o1", v4, "o2")
        h3 = (
            c
            << gf.get_component(
                straight,
                length=_length + 2 * radius + spacing * (3 + 4 * i),
                cross_section=cross_section,
            )
        ).connect("o1", bends[6], "o2")
        h4 = (
            c
            << gf.get_component(
                straight,
                length=_length + 2 * radius + spacing * (5 + 4 * i),
                cross_section=cross_section,
            )
        ).connect("o1", bends[7], "o2")
        p1 = h3["o2"]
        p2 = h4["o2"]
        total_length += 8 * bend_length
        total_length += (
            spacing * (1 + 4 * i)
            + spacing * (3 + 4 * i)
            + spacing * (3 + 4 * i)
            + spacing * (5 + 4 * i)
        )
        total_length += 2 * (_length + 2 * radius + spacing * (1 + 4 * i))
        total_length += 2 * (_length + 2 * radius + spacing * (3 + 4 * i))
        total_length += _length + 2 * radius + spacing * (5 + 4 * i)
        total_length += _length + 2 * radius + spacing * (5 + 4 * i)
    c.add_port("o1", port=p1)
    c.add_port("o2", port=p2)
    c.info["length"] = total_length
    return c
