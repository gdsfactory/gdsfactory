"""couplers.coupler90bend: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.bends.bend_modified_hermite import _is_hermite
from gdsfactory.component_functions.couplers.coupler90 import _align_input
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["coupler90bend"]


def coupler90bend(
    radius: float = 10.0,
    gap: float = 0.2,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
) -> gf.Component:
    """Returns 2 coupled bends.

    Args:
        radius: um.
        gap: um.
        cross_section_inner: spec inner bend.
        cross_section_outer: spec outer bend.
        bend: for bend.

    ```text
            r   3 4
            |   | |
            |  / /
            | / /
        2____/ /
        1_____/
    ```

    Notes:
        The outer guide runs from `o1` to `o4`, the inner from `o2` to
        `o3`. With a modified Hermite bend the outer guide follows the
        inner guide's varying-width wall.
    """
    cross_section_inner = gf.get_cross_section(cross_section_inner)
    cross_section_outer = gf.get_cross_section(cross_section_outer)
    c = gf.Component("coupler90bend")
    _, outer_width = core(cross_section_outer)
    inside = gf.get_cell(bend)(radius=radius, cross_section=cross_section_inner)
    spacing = gap + outer_width / 2 + inside["o1"].width / 2
    inner = c << inside
    if _is_hermite(inside):
        outer = c << gf.get_cell("_hermite_bus")(
            inner=inside, angle=90, gap=gap, cross_section=cross_section_outer
        )
    else:
        outer = c << gf.get_cell(bend)(
            radius=radius + spacing, cross_section=cross_section_outer
        )
    _align_input(inner)
    _align_input(outer)
    inner.movey(spacing)
    c.add_port("o1", port=outer["o1"])
    c.add_port("o2", port=inner["o1"])
    c.add_port("o3", port=inner["o2"])
    c.add_port("o4", port=outer["o2"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
