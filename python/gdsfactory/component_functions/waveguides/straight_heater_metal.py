"""waveguides.straight_heater_metal: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.tapers._helpers import core, profile

__all__ = [
    "straight_heater_metal",
    "straight_heater_metal_90_90",
    "straight_heater_metal_simple",
    "straight_heater_metal_undercut",
    "straight_heater_metal_undercut_90_90",
]


def _heater_width(
    cross_section: gf.CrossSection, heater_cross_section: gf.CrossSection
) -> float:
    """The heater metal's width in `cross_section`, else `heater_cross_section`'s
    own where the profile has no band on that layer."""
    layer, width = core(heater_cross_section)
    drawn = sum(hi - lo for band, lo, hi in cross_section.bands() if band == layer)
    return drawn or width


def straight_heater_metal_simple(
    length: float = 320.0,
    cross_section_heater: gf.cross_section.CrossSectionSpec = "heater_metal",
    cross_section_waveguide_heater: gf.cross_section.CrossSectionSpec = "strip_heater_metal",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
    port_orientation1: int | None = None,
    port_orientation2: int | None = None,
    heater_taper_length: float = 5.0,
    ohms_per_square: float | None = None,
    *,
    straight: gt.ComponentSpecOrComponent,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns a thermal phase shifter that has properly fixed electrical connectivity to extract a suitable electrical netlist and models.

    dimensions from <https://doi.org/10.1364/OE.27.010456>.

    Args:
        length: of the waveguide.
        cross_section_heater: for heated sections. heater metal only.
        cross_section_waveguide_heater: for heated sections.
        via_stack: via stack.
        port_orientation1: left via stack port orientation. None adds all orientations.
        port_orientation2: right via stack port orientation. None adds all orientations.
        heater_taper_length: minimizes current concentrations from heater to via_stack.
        ohms_per_square: to calculate resistance.

    Notes:
        A `cross_section_waveguide_heater` straight with a heater via stack
        `heater_taper_length` beyond each end and a `cross_section_heater` taper
        reaching each stack; `ohms_per_square` records the heater resistance.
    """
    waveguide_heater = gf.get_cross_section(cross_section_waveguide_heater)
    heater_cross_section = gf.get_cross_section(cross_section_heater)
    c = gf.Component("straight_heater_metal_simple")
    wg = c << gf.get_cell(straight)(length=length, cross_section=waveguide_heater)
    c.add_ports(wg.ports)
    # gdsfactory's `strip_heater_metal` straight carries the heater band's
    # electrical ports too; the demo's cross-section does not, so add them.
    heater_layer, heater = core(heater_cross_section)
    c.add_port(
        "e1",
        0,
        0,
        180 if port_orientation1 is None else port_orientation1,
        profile(heater_cross_section, heater, heater_layer),
        port_type="electrical",
    )
    c.add_port(
        "e2",
        length,
        0,
        0 if port_orientation2 is None else port_orientation2,
        profile(heater_cross_section, heater, heater_layer),
        port_type="electrical",
    )
    via = gf.get_cell(via_stack)()
    dx = via.xsize / 2 + heater_taper_length
    west = (c << via).move((wg.xmin - dx, wg.y))
    east = (c << via).move((wg.xmax + dx, wg.y))
    for port in west.ports:
        c.add_port("l_" + port.name, port=port, port_type="electrical")
    for port in east.ports:
        c.add_port("r_" + port.name, port=port, port_type="electrical")
    heater = core(heater_cross_section)[1]
    if heater_taper_length:
        # The taper starts at the port it meets, as gdsfactory9's does: a PDK's
        # via stack may have ports narrower than its body, and the two stacks
        # need not agree.
        (
            c
            << gf.get_cell(taper)(
                length=heater_taper_length,
                width1=west["e3"].width,
                width2=heater,
                cross_section=heater_cross_section,
                port_types=("electrical", "electrical"),
            )
        ).connect("o1", west["e3"], allow_layer_mismatch=True)
        (
            c
            << gf.get_cell(taper)(
                length=heater_taper_length,
                width1=east["e1"].width,
                width2=heater,
                cross_section=heater_cross_section,
                port_types=("electrical", "electrical"),
            )
        ).connect("o1", east["e1"], allow_layer_mismatch=True)
    c.info["length"] = length
    squares = length / _heater_width(waveguide_heater, heater_cross_section)
    c.info["resistance"] = ohms_per_square * squares if ohms_per_square else None
    for prefix in ("l_", "r_"):
        c.add_pin(
            prefix[0], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    return c


def straight_heater_metal_undercut(
    length: float = 320.0,
    length_undercut_spacing: float = 6.0,
    length_undercut: float = 30.0,
    length_straight: float = 0.1,
    length_straight_input: float = 15.0,
    with_undercut: bool = True,
    port_orientation1: int | None = -1,
    port_orientation2: int | None = -1,
    heater_taper_length: float = 5.0,
    ohms_per_square: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_heater: gf.cross_section.CrossSectionSpec = "heater_metal",
    cross_section_waveguide_heater: gf.cross_section.CrossSectionSpec = "strip_heater_metal",
    cross_section_heater_undercut: gf.cross_section.CrossSectionSpec = "strip_heater_metal_undercut",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
    *,
    straight: gt.ComponentSpecOrComponent,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns a thermal phase shifter.

    dimensions from <https://doi.org/10.1364/OE.27.010456>

    Args:
        length: of the waveguide.
        length_undercut_spacing: from undercut regions.
        length_undercut: length of each undercut section.
        length_straight: length of the straight waveguide.
        length_straight_input: from input port to where trenches start.
        with_undercut: isolation trenches for higher efficiency.
        port_orientation1: left via stack port orientation. None adds all orientations.
        port_orientation2: right via stack port orientation. None adds all orientations.
        heater_taper_length: minimizes current concentrations from heater to via_stack.
        ohms_per_square: to calculate resistance.
        cross_section: for waveguide ports.
        cross_section_heater: for heated sections. heater metal only.
        cross_section_waveguide_heater: for heated sections.
        cross_section_heater_undercut: for heated sections with undercut.
        via_stack: via stack.

    Notes:
        A thermal phase shifter: a `component_sequence` of straights, some with
        undercut trenches, with a heater via stack and taper at each end.

        The profiles and the via stack are gdsfactory9's **parameters**, resolved at
        build time in the build's context: a body that
        calls `strip()`/`heater_metal()` for itself pins the generic process, and a
        foundry caller's profile and stack then cannot reach the references it
        builds. A caller passes a factory, a profile, or - for the stack - a built
        component.

    """
    cross_section = gf.get_cross_section(cross_section)
    cross_section_heater = gf.get_cross_section(cross_section_heater)
    cross_section_waveguide_heater = gf.get_cross_section(
        cross_section_waveguide_heater
    )
    """A thermal phase shifter: a `component_sequence` of straights, some with
    undercut trenches, with a heater via stack and taper at each end.
    gdsfactory takes the cross-sections and via stack as parameters; here they
    are its defaults, and the sequence is placed inline."""
    period = length_undercut + length_undercut_spacing
    n = int((length - 2 * length_straight_input) // period)
    length_straight_input = (length - n * period) / 2
    if n < 1:
        raise ValueError("length is too short")
    if length_straight > length_straight_input:
        raise ValueError("length_straight must be smaller than length_straight_input")
    length_straight_input -= length_straight
    undercut = (
        gf.get_cross_section(cross_section_heater_undercut)
        if with_undercut
        else cross_section_waveguide_heater
    )
    symbols = {
        "_": (
            gf.get_cell(straight)(length=length_straight, cross_section=cross_section),
            "o1",
            "o2",
        ),
        "-": (
            gf.get_cell(straight)(
                length=length_straight_input,
                cross_section=cross_section_waveguide_heater,
            ),
            "o1",
            "o2",
        ),
        "U": (
            gf.get_cell(straight)(length=length_undercut, cross_section=undercut),
            "o1",
            "o2",
        ),
        "H": (
            gf.get_cell(straight)(
                length=length_undercut_spacing,
                cross_section=cross_section_waveguide_heater,
            ),
            "o1",
            "o2",
        ),
    }
    c = gf.Component("straight_heater_metal_undercut")
    geometry.sequence(c, "_-" + n * "UH" + "-_", symbols)
    via = gf.get_component(via_stack)
    dx = via.xsize / 2 + heater_taper_length - length_straight
    west = (c << via).movex(-dx)
    east = (c << via).movex(+dx + length)
    for prefix, reference, orientation in (
        ("l_", west, port_orientation1),
        ("r_", east, port_orientation2),
    ):
        for port in reference.ports:
            if orientation < 0 or port.orientation == orientation:
                c.add_port(prefix + port.name, port=port, port_type="electrical")
    heater = core(cross_section_heater)[1]
    # The via stack is the caller's, so each taper starts at the port it meets,
    # as gdsfactory9's does: a PDK's via stack may have ports narrower than its
    # body, and the two stacks need not agree.
    (
        c
        << gf.get_cell(taper)(
            length=heater_taper_length,
            width1=west["e3"].width,
            width2=heater,
            cross_section=cross_section_heater,
            port_types=("electrical", "electrical"),
        )
    ).connect("o1", west["e3"], allow_layer_mismatch=True)
    (
        c
        << gf.get_cell(taper)(
            length=heater_taper_length,
            width1=east["e1"].width,
            width2=heater,
            cross_section=cross_section_heater,
            port_types=("electrical", "electrical"),
        )
    ).connect("o1", east["e1"], allow_layer_mismatch=True)
    c.info["length"] = length
    # The `length_straight` ends carry no heater.
    guide_width = _heater_width(cross_section_waveguide_heater, cross_section_heater)
    undercut_width = _heater_width(undercut, cross_section_heater)
    guide_length = 2 * length_straight_input + n * length_undercut_spacing
    squares = guide_length / guide_width + n * length_undercut / undercut_width
    c.info["resistance"] = ohms_per_square * squares if ohms_per_square else 0
    for prefix in ("l_", "r_"):
        c.add_pin(
            prefix[0], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def straight_heater_metal(
    length: float = 320.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_heater: gf.cross_section.CrossSectionSpec = "heater_metal",
    cross_section_waveguide_heater: gf.cross_section.CrossSectionSpec = "strip_heater_metal",
    cross_section_heater_undercut: gf.cross_section.CrossSectionSpec = "strip_heater_metal_undercut",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
    *,
    straight_heater_metal_undercut: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`straight_heater_metal_undercut` without undercut (gdsfactory9's alias).

    Args:
        length: of the waveguide.
        cross_section: for waveguide ports.
        cross_section_heater: for heated sections. heater metal only.
        cross_section_waveguide_heater: for heated sections.
        cross_section_heater_undercut: for heated sections with undercut.
        via_stack: via stack.

    Notes:
        The profiles and the via stack are its parameters and are handed to the cell
        it places: a reference built inside must be drawn
        in the caller's process.

    """
    c = gf.Component("straight_heater_metal")
    child = c << gf.get_cell(straight_heater_metal_undercut)(
        length=length,
        with_undercut=False,
        length_straight_input=0.1,
        length_undercut=5.0,
        length_undercut_spacing=0.0,
        cross_section=cross_section,
        cross_section_heater=cross_section_heater,
        cross_section_waveguide_heater=cross_section_waveguide_heater,
        cross_section_heater_undercut=cross_section_heater_undercut,
        via_stack=via_stack,
    )
    c.add_ports(child.ports)
    # gdsfactory's `straight_heater_metal` is the undercut alias, so it carries
    # the same `length`/`resistance` info.
    c.copy_child_info(child.cell)
    for prefix in ("l_", "r_"):
        c.add_pin(
            prefix[0], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def straight_heater_metal_90_90(
    length: float = 320.0,
    *,
    straight_heater_metal_undercut: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`straight_heater_metal` with north-facing heater ports (gdsfactory9's alias).

    Args:
        length: of the waveguide.
    """
    c = gf.Component("straight_heater_metal_90_90")
    c.add_ports(
        (
            c
            << gf.get_cell(straight_heater_metal_undercut)(
                length=length,
                with_undercut=False,
                length_straight_input=0.1,
                length_undercut=5.0,
                length_undercut_spacing=0.0,
                port_orientation1=90,
                port_orientation2=90,
            )
        ).ports
    )
    for prefix in ("l_", "r_"):
        c.add_pin(
            prefix[0], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def straight_heater_metal_undercut_90_90(
    length: float = 320.0,
    *,
    straight_heater_metal_undercut: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`straight_heater_metal_undercut` with north-facing heater ports
    (gdsfactory9's alias).

    Args:
        length: of the waveguide.
    """
    c = gf.Component("straight_heater_metal_undercut_90_90")
    c.add_ports(
        (
            c
            << gf.get_cell(straight_heater_metal_undercut)(
                length=length, port_orientation1=90, port_orientation2=90
            )
        ).ports
    )
    for prefix in ("l_", "r_"):
        c.add_pin(
            prefix[0], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
