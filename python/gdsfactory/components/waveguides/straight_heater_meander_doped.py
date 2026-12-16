from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.components.vias.via_stack import via_stack_heater_meander_doped

__all__ = ["straight_heater_meander_doped", "via_stack_heater_meander_doped"]


@gf.cell(symbol="straight-meander-heater")
def straight_heater_meander_doped(
    length: float = 300.0,
    spacing: float = 2.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    heater_width: float = 1.5,
    extension_length: float = 15.0,
    layers_doping: tuple[str, ...] = ("P", "PP", "PPP"),
    radius: float = 5.0,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_meander_doped",
    port_orientation1: float | None = -1.0,
    port_orientation2: float | None = -1.0,
    straight_widths: Sequence[float] = (0.8, 0.9, 0.8),
    taper_length: float = 10.0,
) -> gf.Component:
    """Returns a meander based heater.

    based on SungWon Chung, Makoto Nakai, and Hossein Hashemi,
    Low-power thermo-optic silicon modulator for large-scale photonic integrated systems
    Opt. Express 27, 13430-13459 (2019)
    <https://www.osapublishing.org/oe/abstract.cfm?URI=oe-27-9-13430>

    Args:
        length: total length of the optical path.
        spacing: waveguide spacing (center to center).
        cross_section: for waveguide.
        heater_width: for heater.
        extension_length: of input and output optical ports.
        layers_doping: doping layers to be used for heater.
        radius: for the meander bends.
        via_stack: for the heater to via_stack metal.
        port_orientation1: in degrees. None adds all orientations.
        port_orientation2: in degrees. None adds all orientations.
        straight_widths: width of the straight sections.
        taper_length: from the cross_section.

    Notes:
        A doped meander heater: three straights of `straight_widths`, each tapered
        to the profile and looped back, over a doped heater with a via stack at each end.
    """
    return cf.straight_heater_meander_doped(
        length=length,
        spacing=spacing,
        cross_section=cross_section,
        heater_width=heater_width,
        extension_length=extension_length,
        layers_doping=layers_doping,
        radius=radius,
        via_stack=via_stack,
        port_orientation1=port_orientation1,
        port_orientation2=port_orientation2,
        straight_widths=straight_widths,
        taper_length=taper_length,
        straight="straight",
        taper_cross_section_linear="taper_cross_section_linear",
    )
