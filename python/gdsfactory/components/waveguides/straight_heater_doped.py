import gdsfactory as gf
from gdsfactory.component_functions.tapers.taper_cross_section import (
    taper_cross_section,
)
from gdsfactory.component_functions.vias.via_stack import (
    via_stack_m1_mtop,
    via_stack_npp_m1,
    via_stack_slab_npp_m3,
)
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import (
    rib_heater_doped,
    strip_heater_doped,
    strip_rib_tip,
)
import gdsfactory.component_functions as cf


@gf.cell(symbol="straight-doped-heater")
def straight_heater_doped_rib(
    length=320.0,
    nsections=3,
    width=0.5,
    xoffset_tip1=0.2,
    xoffset_tip2=0.4,
    cross_section: gf.cross_section.CrossSectionSpec = None,
    via_stack=None,
    via_stack_metal="via_stack_m1_mtop",
    cross_section_heater: gf.cross_section.CrossSectionSpec = None,
    via_stack_metal_size=(10.0, 10.0),
    via_stack_size=(10.0, 10.0),
    taper="taper_cross_section",
    heater_width=2.0,
    heater_gap=0.8,
    via_stack_gap=0.0,
):
    r"""Returns a doped thermal phase shifter.

    dimensions from <https://doi.org/10.1364/OE.27.010456>

    Args:
        length: of the waveguide in um.
        nsections: between via_stacks.
        width: waveguide width on the ridge.
        xoffset_tip1: distance in um from input taper to via_stack.
        xoffset_tip2: distance in um from output taper to via_stack.
        cross_section: for the input/output ports.
        via_stack: optional function to connect the heater strip.
        via_stack_metal: function to connect the metal area.
        cross_section_heater: for the heater.
        via_stack_metal_size: x, y size in um.
        via_stack_size: x, y size in um.
        taper: optional taper spec.
        heater_width: in um.
        heater_gap: in um.
        via_stack_gap: from edge of via_stack to waveguide.

    ```text
                              length
        |<--------------------------------------------->|
        |              length_section                   |
        |    <--------------------------->              |
        |  length_via_stack                             |
        |    <------->                             taper|
        |    __________                   _________     |
        |   |          |                  |        |    |
        |   | via_stack|__________________|        |    |
        |   |  size    |  heater width    |        |    |
        |  /|__________|__________________|________|\   |
        | / |             heater_gap               | \  |
        |/  |______________________________________|  \ |
         \  |_______________width__________________|  /
          \ |                                      | /
           \|_____________heater_gap______________ |/
            |        |                    |        |
            |        |____heater_width____|        |
            |        |                    |        |
            |________|                    |________|
    ```

        taper         cross_section_heater



    ```text
                                   |<------width------>|
                                    ____________________ heater_gap             slab_gap
             top_via_stack         |                   |<---------->| bot_via_stack   <-->
         ___ ______________________|                   |___________________________|___
        |   |            |               undoped Si                 |              |   |
        |   |layer_heater|               intrinsic region           |layer_heater  |   |
        |___|____________|__________________________________________|______________|___|
                                                                     <------------>
                                                                      heater_width
        <------------------------------------------------------------------------------>
                                       slab_width
    ```

    Notes:
        A doped thermal phase shifter: a `rib_heater_doped` straight between two
        `taper_cross_section`s, with a via stack top and bottom and a via-stack rail
        above and below. gdsfactory9 takes the cross-sections, via stacks and taper as
        parameters; here they default to `strip_rib_tip` and `via_stack_slab_npp_m3`,
        and the flatten only changes the hierarchy.
    """
    return cf.straight_heater_doped_rib(
        length=length,
        nsections=nsections,
        heater_width=heater_width,
        heater_gap=heater_gap,
        via_stack_gap=via_stack_gap,
        width=width,
        xoffset_tip1=xoffset_tip1,
        xoffset_tip2=xoffset_tip2,
        cross_section=cross_section,
        via_stack=via_stack,
        cross_section_heater=cross_section_heater,
        via_stack_metal_size=via_stack_metal_size,
        via_stack_size=via_stack_size,
        taper=taper,
        straight="straight",
    )


@gf.cell(symbol="straight-doped-heater")
def straight_heater_doped_strip(
    length=320.0,
    nsections=3,
    width=0.5,
    xoffset_tip1=0.2,
    xoffset_tip2=0.4,
    cross_section: gf.cross_section.CrossSectionSpec = None,
    via_stack="via_stack_npp_m1",
    via_stack_metal="via_stack_m1_mtop",
    cross_section_heater: gf.cross_section.CrossSectionSpec = None,
    via_stack_metal_size=(10.0, 10.0),
    via_stack_size=(10.0, 10.0),
    taper="taper_cross_section",
    heater_width=2.0,
    heater_gap=0.8,
    via_stack_gap=0.0,
):
    r"""Top view.

    Args:
        length: of the waveguide in um.
        nsections: between via_stacks.
        width: waveguide width on the ridge.
        xoffset_tip1: distance in um from input taper to via_stack.
        xoffset_tip2: distance in um from output taper to via_stack.
        cross_section: for the input/output ports.
        via_stack: optional function to connect the heater strip.
        via_stack_metal: function to connect the metal area.
        cross_section_heater: for the heater.
        via_stack_metal_size: x, y size in um.
        via_stack_size: x, y size in um.
        taper: optional taper spec.
        heater_width: in um.
        heater_gap: in um.
        via_stack_gap: from edge of via_stack to waveguide.

    ```text
                              length
          <-|--------|--------------------------------->
            |        | length_section
            |<--------------------------->
           length_via_stack
            |<------>|
            |________|_______________________________
           /|        |____________________|          |
          / |viastack|                    |via_stack |
          \ | size   |____________________|          |
           \|________|____________________|__________|
                                          |          |
                      cross_section_heater|          |
                                          |          |
                                          |          |
                                          |__________|
    ```

    cross_section

    ```text
                                  |<------width------>|
          ____________             ___________________               ______________
         |            |           |     undoped Si    |             |              |
         |layer_heater|           |  intrinsic region |<----------->| layer_heater |
         |____________|           |___________________|             |______________|
                                                                     <------------>
                                                        heater_gap     heater_width
    ```

    Notes:
        `straight_heater_doped_rib` on a `strip_heater_doped` profile with
        `via_stack_npp_m1` stacks.
    """
    return cf.straight_heater_doped_strip(
        length=length,
        nsections=nsections,
        heater_width=heater_width,
        heater_gap=heater_gap,
        via_stack_gap=via_stack_gap,
        width=width,
        xoffset_tip1=xoffset_tip1,
        xoffset_tip2=xoffset_tip2,
        cross_section=cross_section,
        via_stack=via_stack,
        cross_section_heater=cross_section_heater,
        via_stack_metal=via_stack_metal,
        via_stack_metal_size=via_stack_metal_size,
        via_stack_size=via_stack_size,
        taper=taper,
        straight_heater_doped_rib="straight_heater_doped_rib",
    )
