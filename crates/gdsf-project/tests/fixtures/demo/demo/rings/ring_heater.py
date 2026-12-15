import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.couplers.coupler_ring import coupler_ring
from gdsfactory.component_functions.vias.via_stack import via_stack_heater_mtop_mini
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import (
    heater_metal,
    strip,
    strip_heater_metal,
)
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.rings.ring_heater import _ring_double_heater


@gf.cell(symbol="ring-double-heater")
def ring_double_heater(
    gap=0.2,
    gap_top=None,
    gap_bot=None,
    radius=10.0,
    length_x=1.0,
    length_y=0.01,
    coupler_ring="coupler_ring",
    coupler_ring_top=None,
    straight="straight",
    bend="bend_euler",
    cross_section_heater: gf.cross_section.CrossSectionSpec = "heater_metal",
    cross_section_waveguide_heater: gf.cross_section.CrossSectionSpec = "strip_heater_metal",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    via_stack="via_stack_heater_mtop_mini",
    port_orientation=None,
    via_stack_offset=(1, 0),
    via_stack_size=None,
    with_drop=True,
    length_extension=None,
    length_extension_top=None,
    length_extension_bot=None,
):
    """Returns a double bus ring with heater on top.

    two couplers (ct: top, cb: bottom)
    connected with two vertical straights (sl: left, sr: right)

    Args:
        gap: gap between for coupler.
        gap_top: gap for the top coupler. Defaults to gap.
        gap_bot: gap for the bottom coupler. Defaults to gap.
        radius: for the bend and coupler.
        length_x: ring coupler length.
        length_y: vertical straight length.
        coupler_ring: ring coupler spec.
        coupler_ring_top: ring coupler spec for coupler away from vias (defaults to coupler_ring)
        straight: straight spec.
        bend: bend spec.
        cross_section_heater: for heater.
        cross_section_waveguide_heater: for waveguide with heater.
        cross_section: for regular waveguide.
        via_stack: for heater to routing metal.
        port_orientation: for electrical ports to promote from via_stack.
        via_stack_offset: x,y offset for via_stack.
        via_stack_size: size of via_stack.
        with_drop: adds drop ports.
        length_extension: straight length extension at the end of the coupler bottom ports.
        length_extension_top: straight length extension at the end of the coupler top ports.
        length_extension_bot: straight length extension at the end of the coupler bottom ports.

    ```text
           o2──────▲─────────o3
                   │gap_top
           xx──────▼─────────xxx
          xxx                   xxx
        xxx                       xxx
       xx                           xxx
       x                             xxx
      xx                              xx▲
      xx                              xx│length_y
      xx                              xx▼
      xx                             xx
       xx          length_x          x
        xx     ◄───────────────►    x
         xx                       xxx
           xx                   xxx
            xxx──────▲─────────xxx
                     │gap
             o1──────▼─────────o4
    ```

    Notes:
        An add-drop ring whose bends carry a heater: two `coupler_ring`s whose
        bends are `cross_section_waveguide_heater`, joined by heater risers and
        bridged by a `cross_section_heater` top, with a `via_stack` on each side.
        `o1`/`o2` are the lower bus, `o3`/`o4` the upper; `l_e*`/`r_e*` are the via
        stacks' ports (`port_orientation` selects which to promote).
    """
    return cf.ring_double_heater(
        gap=gap,
        gap_top=gap_top,
        gap_bot=gap_bot,
        radius=radius,
        length_x=length_x,
        length_y=length_y,
        coupler_ring=coupler_ring,
        coupler_ring_top=coupler_ring_top,
        straight=straight,
        bend=bend,
        cross_section_heater=cross_section_heater,
        cross_section_waveguide_heater=cross_section_waveguide_heater,
        cross_section=cross_section,
        via_stack=via_stack,
        port_orientation=port_orientation,
        via_stack_offset=via_stack_offset,
        via_stack_size=via_stack_size,
        with_drop=with_drop,
        length_extension=length_extension,
        length_extension_top=length_extension_top,
        length_extension_bot=length_extension_bot,
    )


@gf.cell(symbol="ring-single-heater")
def ring_single_heater(
    gap=0.2,
    gap_top=0.0,
    gap_bot=0.0,
    radius=10.0,
    length_x=1.0,
    length_y=0.01,
    length_extension=0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """`ring_double_heater` without the drop: the top coupler is replaced by two
    heater bends and a straight, so the ring is an all-pass one. Ports `o1`/`o2`
    are the bus, `l_e*`/`r_e*` the via stacks'.

    Args:
        gap: gap between for coupler.
        gap_top: gap for the top coupler. Defaults to gap.
        gap_bot: gap for the bottom coupler. Defaults to gap.
        radius: for the bend and coupler.
        length_x: ring coupler length.
        length_y: vertical straight length.
        length_extension: straight length extension at the end of the coupler bottom ports.
        cross_section: for regular waveguide.

    ```text
           o2──────▲─────────o3
                   │gap_top
           xx──────▼─────────xxx
          xxx                   xxx
        xxx                       xxx
       xx                           xxx
       x                             xxx
      xx                              xx▲
      xx                              xx│length_y
      xx                              xx▼
      xx                             xx
       xx          length_x          x
        xx     ◄───────────────►    x
         xx                       xxx
           xx                   xxx
            xxx──────▲─────────xxx
                     │gap
             o1──────▼─────────o4
    ```
    """
    return cf.ring_single_heater(
        gap=gap,
        gap_top=gap_top,
        gap_bot=gap_bot,
        radius=radius,
        length_x=length_x,
        length_y=length_y,
        length_extension=length_extension,
        cross_section=cross_section,
    )
