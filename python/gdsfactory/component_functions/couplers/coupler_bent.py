"""couplers.coupler_bent: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.tapers._helpers import at_width

__all__ = ["coupler_bent", "coupler_bent_half"]


def coupler_bent_half(
    gap: float = 0.2,
    radius: float = 26.0,
    length: float = 8.6,
    width1: float = 0.4,
    width2: float = 0.4,
    length_straight: float = 10.0,
    length_straight_exit: float = 18.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns Broadband SOI curved / straight directional coupler.

    Args:
        gap: gap.
        radius: radius coupling.
        length: coupler_length.
        width1: width1.
        width2: width2.
        length_straight: input and output straight length.
        length_straight_exit: length straight exit.
        cross_section: the profile of both guides, at `width1` and `width2`.

    Notes:
        Half of a bent directional coupler: an outer guide of `width1` and an
        inner of `width2` bending down together over `length` of arc, then
        parting, the inner one bending away. Ports `o1`/`o2` at the outer/inner
        starts, `o3`/`o4` at their ends.
    """
    radius_outer = radius + (width1 + gap) / 2
    radius_inner = radius - (width2 + gap) / 2
    alpha = round(math.degrees(length / (2 * radius)), 4)

    def arc(r: float, angle: float) -> tuple[list[tuple[float, float]], float, float]:
        return geometry.arc(r, angle), 0, angle

    def run(length: float) -> tuple[list[tuple[float, float]], float, float]:
        return geometry.straight_points(length, 100), 0, 0

    outer, outer_end = geometry.join(
        arc(radius_outer, -alpha),
        run(length),
        arc(radius_outer, alpha),
        run(length_straight_exit),
    )
    inner, inner_end = geometry.join(
        arc(radius_inner, -alpha),
        run(length),
        arc(radius_inner, -alpha),
        arc(radius_inner, 2 * alpha),
        run(length_straight),
    )
    c = gf.Component("coupler_bent_half")
    dy_outer, dy_inner = (width1 + gap) / 2, -(width2 + gap) / 2
    geometry.sweep(
        c,
        [(x, y + dy_outer) for x, y in outer],
        at_width(cross_section, width1),
        0,
        outer_end,
        ports=("o1", "o3"),
    )
    geometry.sweep(
        c,
        [(x, y + dy_inner) for x, y in inner],
        at_width(cross_section, width2),
        0,
        inner_end,
        ports=("o2", "o4"),
    )
    return c


def coupler_bent(
    gap: float = 0.2,
    radius: float = 26.0,
    length: float = 8.6,
    width1: float = 0.4,
    width2: float = 0.4,
    length_straight: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    coupler_bent_half: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns Broadband SOI curved / straight directional coupler.

    based on: <https://doi.org/10.1038/s41598-017-07618-6>.

    Args:
        gap: gap.
        radius: radius coupling.
        length: coupler_length.
        width1: width1.
        width2: width2.
        length_straight: input and output straight length.
        cross_section: the profile of both guides, at `width1` and `width2`.

    Notes:
        A bent directional coupler: two `coupler_bent_half`s joined back to
        back, the left one mirrored.
    """
    c = gf.Component("coupler_bent")
    half = gf.get_cell(coupler_bent_half)(
        gap=gap,
        radius=radius,
        length=length,
        width1=width1,
        width2=width2,
        length_straight=length_straight,
        cross_section=cross_section,
    )
    right = c << half
    left = (c << half).connect("o1", right["o1"], mirror=True)
    c.add_port("o1", port=left["o3"])
    c.add_port("o2", port=left["o4"])
    c.add_port("o3", port=right["o3"])
    c.add_port("o4", port=right["o4"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
