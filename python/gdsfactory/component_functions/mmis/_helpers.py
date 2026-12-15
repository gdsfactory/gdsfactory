"""mmis._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.tapers._helpers import core


def _mmi(
    name: str,
    ins: Sequence[float],
    outs: Sequence[float],
    width: float,
    width_taper: float,
    length_taper: float,
    length_mmi: float,
    width_mmi: float,
    cross_section: gf.cross_section.CrossSectionSpec,
    taper: "gt.ComponentSpecOrComponent" = "taper",
    straight: "gt.ComponentSpecOrComponent" = "straight",
) -> gf.Component:
    """A section of `length_mmi` x `width_mmi` (the `straight` spec at
    `width_mmi`) with tapers at heights `ins` (west) and `outs` (east, turned
    half round), each taper's narrow end a port of the MMI, named `o1`... in
    gdsfactory9's clockwise order: inputs bottom to top, then outputs top to
    bottom."""
    from gdsfactory.cross_section import with_width

    c = gf.Component(name)
    _, core_width = core(cross_section)
    xs_mmi = with_width(gf.get_cross_section(cross_section), width_mmi)
    c << gf.get_component(straight, length=length_mmi, cross_section=xs_mmi)
    tip = gf.get_cell(taper)(
        length=length_taper,
        width1=width or core_width,
        width2=width_taper,
        cross_section=cross_section,
    )
    west = [(c << tip).move((-length_taper, y)) for y in sorted(ins)]
    east = [
        (c << tip).rotate(180).move((length_mmi + length_taper, y))
        for y in sorted(outs, reverse=True)
    ]
    for index, ref in enumerate(west + east):
        c.add_port(f"o{index + 1}", port=ref["o1"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
