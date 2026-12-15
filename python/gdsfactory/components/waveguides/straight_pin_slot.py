import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["straight_pin_slot", "straight_pn_slot"]


@gf.cell(symbol="straight-pin")
def straight_pin_slot(
    length: float = 500.0,
    cross_section: gf.cross_section.CrossSectionSpec = "pin",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_m1_mtop",
    via_stack_width: float = 10.0,
    via_stack_slab: gt.ComponentSpecOrComponent = "via_stack_slab_m1_horizontal",
    via_stack_slab_top: gt.ComponentSpecOrComponent | None = None,
    via_stack_slab_bot: gt.ComponentSpecOrComponent | None = None,
    via_stack_slab_width: float | None = None,
    via_stack_spacing: float = 3.0,
    via_stack_slab_spacing: float = 2.0,
    taper: gt.ComponentSpecOrComponent = "taper_strip_to_ridge",
    width: float | None = None,
) -> gf.Component:
    """Returns a PIN straight waveguide with slotted via.

    <https://doi.org/10.1364/OE.26.029983>

    500um length for PI phase shift
    <https://ieeexplore.ieee.org/document/8268112>

    to go beyond 2PI, you will need at least 1mm
    <https://ieeexplore.ieee.org/document/8853396/>

    Args:
        length: of the waveguide.
        cross_section: for the waveguide.
        via_stack: for via_stacking the metal.
        via_stack_width: in um.
        via_stack_slab: function for the component via_stacking the slab.
        via_stack_slab_top: Optional, defaults to via_stack_slab.
        via_stack_slab_bot: Optional, defaults to via_stack_slab.
        via_stack_slab_width: defaults to via_stack_width.
        via_stack_spacing: spacing between via_stacks.
        via_stack_slab_spacing: spacing between via_stacks slabs.
        taper: optional taper.
        width: width of the waveguide. If None, it will use the width of the cross_section.

    Notes:
        A PIN straight with slotted via (gdsfactory9's `straight_pin_slot`): a
        `straight` on the `pin` profile between two tapers, with an M1-MTOP
        `via_stack` above and below and a horizontal-slot slab stack between.
    """
    return cf.straight_pin_slot(
        length=length,
        cross_section=cross_section,
        via_stack=via_stack,
        via_stack_width=via_stack_width,
        via_stack_slab=via_stack_slab,
        via_stack_slab_top=via_stack_slab_top,
        via_stack_slab_bot=via_stack_slab_bot,
        via_stack_slab_width=via_stack_slab_width,
        via_stack_spacing=via_stack_spacing,
        via_stack_slab_spacing=via_stack_slab_spacing,
        taper=taper,
        width=width,
        straight="straight",
    )


@gf.cell(symbol="straight-pin")
def straight_pn_slot(
    length: float = 500.0,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_m1_mtop",
    via_stack_width: float = 10.0,
    via_stack_slab: gt.ComponentSpecOrComponent = "via_stack_slab_m1_horizontal",
    via_stack_slab_width: float | None = None,
    via_stack_spacing: float = 3.0,
    via_stack_slab_spacing: float = 2.0,
    taper: gt.ComponentSpecOrComponent = "taper_strip_to_ridge",
) -> gf.Component:
    """`straight_pin_slot` on the `pn` profile (gdsfactory9's alias).

    Args:
        length: of the waveguide.
        via_stack: for via_stacking the metal.
        via_stack_width: in um.
        via_stack_slab: function for the component via_stacking the slab.
        via_stack_slab_width: defaults to via_stack_width.
        via_stack_spacing: spacing between via_stacks.
        via_stack_slab_spacing: spacing between via_stacks slabs.
        taper: optional taper.
    """
    return cf.straight_pn_slot(
        length=length,
        via_stack=via_stack,
        via_stack_width=via_stack_width,
        via_stack_slab=via_stack_slab,
        via_stack_slab_width=via_stack_slab_width,
        via_stack_spacing=via_stack_spacing,
        via_stack_slab_spacing=via_stack_slab_spacing,
        taper=taper,
        straight_pin_slot="straight_pin_slot",
    )
