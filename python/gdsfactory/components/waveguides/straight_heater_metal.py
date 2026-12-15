import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.component_functions.xsections import (
    heater_metal,
    strip,
    strip_heater_metal,
    strip_heater_metal_undercut,
)

__all__ = [
    "straight_heater_metal",
    "straight_heater_metal_90_90",
    "straight_heater_metal_simple",
    "straight_heater_metal_undercut",
    "straight_heater_metal_undercut_90_90",
]


@gf.cell(symbol="straight-metal-heater-simple")
def straight_heater_metal_simple(
    length: float = 320.0,
    cross_section_heater: gf.cross_section.CrossSectionSpec = "heater_metal",
    cross_section_waveguide_heater: gf.cross_section.CrossSectionSpec = "strip_heater_metal",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
    port_orientation1: int | None = None,
    port_orientation2: int | None = None,
    heater_taper_length: float = 5.0,
    ohms_per_square: float | None = None,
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
    return cf.straight_heater_metal_simple(
        length=length,
        cross_section_heater=cross_section_heater,
        cross_section_waveguide_heater=cross_section_waveguide_heater,
        via_stack=via_stack,
        port_orientation1=port_orientation1,
        port_orientation2=port_orientation2,
        heater_taper_length=heater_taper_length,
        ohms_per_square=ohms_per_square,
        straight="straight",
        taper="taper",
    )


@gf.cell(symbol="straight-metal-heater")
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
    cross_section: gf.cross_section.CrossSectionSpec = strip,
    cross_section_heater: gf.cross_section.CrossSectionSpec = heater_metal,
    cross_section_waveguide_heater: gf.cross_section.CrossSectionSpec = strip_heater_metal,
    cross_section_heater_undercut: gf.cross_section.CrossSectionSpec = strip_heater_metal_undercut,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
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
    return cf.straight_heater_metal_undercut(
        length=length,
        length_undercut_spacing=length_undercut_spacing,
        length_undercut=length_undercut,
        length_straight=length_straight,
        length_straight_input=length_straight_input,
        with_undercut=with_undercut,
        port_orientation1=port_orientation1,
        port_orientation2=port_orientation2,
        heater_taper_length=heater_taper_length,
        ohms_per_square=ohms_per_square,
        cross_section=cross_section,
        cross_section_heater=cross_section_heater,
        cross_section_waveguide_heater=cross_section_waveguide_heater,
        cross_section_heater_undercut=cross_section_heater_undercut,
        via_stack=via_stack,
        straight="straight",
        taper="taper",
    )


@gf.cell(symbol="straight-metal-heater")
def straight_heater_metal(
    length: float = 320.0,
    cross_section: gf.cross_section.CrossSectionSpec = strip,
    cross_section_heater: gf.cross_section.CrossSectionSpec = heater_metal,
    cross_section_waveguide_heater: gf.cross_section.CrossSectionSpec = strip_heater_metal,
    cross_section_heater_undercut: gf.cross_section.CrossSectionSpec = strip_heater_metal_undercut,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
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
    return cf.straight_heater_metal(
        length=length,
        cross_section=cross_section,
        cross_section_heater=cross_section_heater,
        cross_section_waveguide_heater=cross_section_waveguide_heater,
        cross_section_heater_undercut=cross_section_heater_undercut,
        via_stack=via_stack,
        straight_heater_metal_undercut="straight_heater_metal_undercut",
    )


@gf.cell(symbol="straight-heater-north")
def straight_heater_metal_90_90(length: float = 320.0) -> gf.Component:
    """`straight_heater_metal` with north-facing heater ports (gdsfactory9's alias).

    Args:
        length: of the waveguide.
    """
    return cf.straight_heater_metal_90_90(
        length=length, straight_heater_metal_undercut="straight_heater_metal_undercut"
    )


@gf.cell(symbol="straight-heater-north")
def straight_heater_metal_undercut_90_90(length: float = 320.0) -> gf.Component:
    """`straight_heater_metal_undercut` with north-facing heater ports
    (gdsfactory9's alias).

    Args:
        length: of the waveguide.
    """
    return cf.straight_heater_metal_undercut_90_90(
        length=length, straight_heater_metal_undercut="straight_heater_metal_undercut"
    )
