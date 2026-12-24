import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["straight_heater_doped_rib", "straight_heater_doped_strip"]


@gf.cell(symbol="straight-doped-heater")
def straight_heater_doped_rib(
    length: float = 320.0,
    nsections: int = 3,
    width: float = 0.5,
    xoffset_tip1: float = 0.2,
    xoffset_tip2: float = 0.4,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    via_stack: gt.ComponentSpecOrComponent | None = None,
    via_stack_metal: gt.ComponentSpecOrComponent = "via_stack_m1_mtop",
    cross_section_heater: gf.cross_section.CrossSectionSpec | None = None,
    via_stack_metal_size: tuple[float, float] = (10.0, 10.0),
    via_stack_size: tuple[float, float] = (10.0, 10.0),
    taper: gt.ComponentSpecOrComponent = "taper_cross_section",
    heater_width: float = 2.0,
    heater_gap: float = 0.8,
    via_stack_gap: float = 0.0,
) -> gf.Component:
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
        via_stack_metal=via_stack_metal,
        cross_section_heater=cross_section_heater,
        via_stack_metal_size=via_stack_metal_size,
        via_stack_size=via_stack_size,
        taper=taper,
        straight="straight",
    )


@gf.cell(symbol="straight-doped-heater")
def straight_heater_doped_strip(
    length: float = 320.0,
    nsections: int = 3,
    width: float = 0.5,
    xoffset_tip1: float = 0.2,
    xoffset_tip2: float = 0.4,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    via_stack: gt.ComponentSpecOrComponent = "via_stack_npp_m1",
    via_stack_metal: gt.ComponentSpecOrComponent = "via_stack_m1_mtop",
    cross_section_heater: gf.cross_section.CrossSectionSpec | None = None,
    via_stack_metal_size: tuple[float, float] = (10.0, 10.0),
    via_stack_size: tuple[float, float] = (10.0, 10.0),
    taper: gt.ComponentSpecOrComponent = "taper_cross_section",
    heater_width: float = 2.0,
    heater_gap: float = 0.8,
    via_stack_gap: float = 0.0,
) -> gf.Component:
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
