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
    # Keep clockwise taper placement and names, but expose the ports in
    # the supplied position order, even when those heights are unsorted.
    west = sorted(range(len(ins)), key=ins.__getitem__)
    east = sorted(range(len(outs)), key=outs.__getitem__, reverse=True)

    def join(x: float, y: float, heading: float) -> gf.Instance:
        """A taper whose wide end `o2` faces `heading` at `(x, y)`."""
        ref = (c << tip).rotate(heading - tip["o2"].orientation)
        return ref.move(ref["o2"].center, (x, y))

    tips = [join(0, ins[i], 0) for i in west]
    tips += [join(length_mmi, outs[i], 180) for i in east]
    positions = west + [len(ins) + i for i in east]
    for index in sorted(range(len(tips)), key=positions.__getitem__):
        c.add_port(f"o{index + 1}", port=tips[index]["o1"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
