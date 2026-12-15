"""detectors.detector_ge: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["ge_detector_straight_si_contacts"]


def ge_detector_straight_si_contacts(
    length: float = 40.0,
    cross_section: gf.cross_section.CrossSectionSpec = "pn_ge_detector_si_contacts",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_slab_m3",
    via_stack_width: float = 10.0,
    via_stack_spacing: float = 5.0,
    via_stack_offset: float = 0.0,
    taper_length: float = 20.0,
    taper_width: float = 0.8,
    taper_cros_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    straight: gt.ComponentSpecOrComponent,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns a straight Ge on Si detector with silicon contacts.

    There are no contacts on the Ge. These detectors could have lower
    dark current and sensitivity compared to those with contacts in the
    Ge. See Chen et al., "High-Responsivity Low-Voltage 28-Gb/s Ge p-i-n
    Photodetector With Silicon Contacts", Journal of Lightwave Technology 33(4), 2015.

    <https://doi.org/10.1109/JLT.2014.2367134>

    Args:
        length: pd length.
        cross_section: for the waveguide.
        via_stack: for the via_stacks. First element
        via_stack_width: width of the via_stack.
        via_stack_spacing: spacing between via_stacks.
        via_stack_offset: with respect to the detector
        taper_length: length of the taper.
        taper_width: width of the taper.
        taper_cros_section: cross_section of the taper.

    Notes:
        A straight Ge-on-Si detector with silicon contacts (gdsfactory9's
        `ge_detector_straight_si_contacts`): a `straight` on the
        `pn_ge_detector_si_contacts` profile with a `taper` in from the west, and
        a `via_stack` above and below (`top`/`bot` ports).
    """
    cross_section = gf.get_cross_section(cross_section)
    taper_cros_section = gf.get_cross_section(taper_cros_section)
    c = gf.Component("ge_detector_straight_si_contacts")
    _, width = core(taper_cros_section)
    taper_component = gf.get_cell(taper)(
        length=taper_length,
        width1=width,
        width2=taper_width,
        cross_section=taper_cros_section,
    )
    via = gf.get_component(via_stack, size=(length, via_stack_width))
    wg = c << gf.get_cell(straight)(length=length, cross_section=cross_section)
    t1 = (c << taper_component).connect("o2", wg["o1"], allow_width_mismatch=True)
    c.add_port("o1", port=t1["o1"])
    via_top = c << via
    via_bot = c << via
    via_bot.xmin = wg.xmin
    via_top.xmin = wg.xmin
    via_top.ymin = via_stack_spacing / 2 + via_stack_offset
    via_bot.ymax = -via_stack_spacing / 2 + via_stack_offset
    c.add_port("bot", port=via_bot["e3"])
    c.add_port("top", port=via_top["e3"])
    c.add_pin("bot", ["bot"])
    c.add_pin("top", ["top"])
    return c
