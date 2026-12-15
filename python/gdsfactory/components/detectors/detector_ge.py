import gdsfactory as gf
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.tapers.taper import taper
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import pn_ge_detector_si_contacts, strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="ge-photodiode")
def ge_detector_straight_si_contacts(
    length=40.0,
    cross_section: gf.cross_section.CrossSectionSpec = "pn_ge_detector_si_contacts",
    via_stack="via_stack_slab_m3",
    via_stack_width=10.0,
    via_stack_spacing=5.0,
    via_stack_offset=0.0,
    taper_length=20.0,
    taper_width=0.8,
    taper_cros_section="strip",
):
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
    return cf.ge_detector_straight_si_contacts(
        length=length,
        cross_section=cross_section,
        via_stack=via_stack,
        via_stack_width=via_stack_width,
        via_stack_spacing=via_stack_spacing,
        via_stack_offset=via_stack_offset,
        taper_length=taper_length,
        taper_width=taper_width,
        taper_cros_section=taper_cros_section,
        straight="straight",
        taper="taper",
    )
