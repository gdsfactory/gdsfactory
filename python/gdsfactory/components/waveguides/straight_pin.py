import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["straight_pin", "straight_pn"]


@gf.cell(symbol="straight-pin")
def straight_pin(
    length: float = 500.0,
    cross_section: gf.cross_section.CrossSectionSpec = "pin",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_slab_m3",
    via_stack_width: float = 10.0,
    via_stack_spacing: float = 2.0,
    taper: gt.ComponentSpecOrComponent = "taper_strip_to_ridge",
) -> gf.Component:
    """Returns rib waveguide with doping and via_stacks used for PN and PIN modulators.

    For PIN:
    <https://doi.org/10.1364/OE.26.029983>

    500um length for PI phase shift
    <https://ieeexplore.ieee.org/document/8268112>

    to go beyond 2PI, you will need at least 1mm
    <https://ieeexplore.ieee.org/document/8853396/>

    For PN:
    Typical lengths in practice are 2-5mm depending on doping,engineering and application:
    <https://opg.optica.org/oe/fulltext.cfm?uri=oe-21-25-30350&id=275107>
    <https://opg.optica.org/oe/fulltext.cfm?uri=oe-20-11-12014&id=233271>

    Args:
        length: of the waveguide.
        cross_section: for the waveguide.
        via_stack: for the via_stacks.
        via_stack_width: width of the via_stack.
        via_stack_spacing: spacing between via_stacks.
        taper: optional taper.

    Notes:
        A rib PIN phase shifter (gdsfactory9's `straight_pin`): a `straight` on
        the `pin` profile between two tapers, with a `via_stack` on the M1-M3
        stack above and below (`top_`/`bot_` ports). gdsfactory9 takes the
        cross-section, via stack and taper as specs.
    """
    return cf.straight_pin(
        length=length,
        cross_section=cross_section,
        via_stack=via_stack,
        via_stack_width=via_stack_width,
        via_stack_spacing=via_stack_spacing,
        taper=taper,
        straight="straight",
    )


@gf.cell(symbol="straight-pin")
def straight_pn(
    length: float = 2000.0,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_slab_m3",
    via_stack_width: float = 10.0,
    via_stack_spacing: float = 2.0,
    taper: gt.ComponentSpecOrComponent = "taper_strip_to_ridge",
) -> gf.Component:
    """`straight_pin` on the `pn` profile (gdsfactory9's alias).

    Args:
        length: of the waveguide.
        via_stack: for the via_stacks.
        via_stack_width: width of the via_stack.
        via_stack_spacing: spacing between via_stacks.
        taper: optional taper.
    """
    return cf.straight_pn(
        length=length,
        via_stack=via_stack,
        via_stack_width=via_stack_width,
        via_stack_spacing=via_stack_spacing,
        taper=taper,
        straight_pin="straight_pin",
    )
