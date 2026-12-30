"""waveguides.straight_heater_doped: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import warnings

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.xsections import (
    rib_heater_doped,
    strip_heater_doped,
    strip_rib_tip,
)

__all__ = ["straight_heater_doped_rib", "straight_heater_doped_strip"]


def _sized(
    spec: gt.ComponentSpecOrComponent, size_x: float, size_y: float
) -> gf.Component:
    """A via spec sized by `size`."""
    return gf.get_component(spec, size=(size_x, size_y))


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
    *,
    straight: gt.ComponentSpecOrComponent,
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

    def snap(value: float) -> float:
        return round(value * 1000) / 1000

    c = gf.Component("straight_heater_doped_rib")
    cross_section = (
        strip_rib_tip()
        if cross_section is None
        else gf.get_cross_section(cross_section)
    )
    via_stack = via_stack or "via_stack_slab_npp_m3"
    cross_section_heater = (
        gf.get_cross_section(cross_section_heater)
        if cross_section_heater is not None
        else rib_heater_doped(
            heater_width=heater_width, heater_gap=heater_gap, width=width
        )
    )
    taper_component = None
    if taper:
        with warnings.catch_warnings():
            # The doped strips start behind the taper, on purpose.
            warnings.filterwarnings("ignore", "the transition finds no strip to pair")
            taper_component = gf.get_component(
                taper, cross_section1=cross_section, cross_section2=cross_section_heater
            )
    if taper_component is not None:
        length -= taper_component.xsize * 2
    wg = c << gf.get_cell(straight)(
        length=snap(length), cross_section=cross_section_heater
    )
    if taper_component is not None:
        taper1 = (c << taper_component).connect("o2", wg["o1"])
        c.add_port("o1", port=taper1["o1"])
        taper2 = (c << taper_component).mirror()
        taper2.connect("o2", wg["o2"])
        c.add_port("o2", port=taper2["o1"])
    else:
        c.add_port("o1", port=wg["o1"])
        c.add_port("o2", port=wg["o2"])
    metal_size, stack_size = via_stack_metal_size[1], via_stack_size[1]
    via_stack_section = _sized(
        via_stack_metal, via_stack_metal_size[0], via_stack_metal_size[1]
    )
    via_stacks = []
    length_section = snap((length - snap(stack_size)) / nsections)
    x0 = stack_size / 2 - xoffset_tip1
    via_stack_top = None
    via_stack_bot = None
    for i in range(nsections + 1):
        xi = x0 + length_section * i
        (c << via_stack_section).x = xi
        ref = c << via_stack_section
        ref.x = xi
        ref.y = metal_size if i % 2 == 0 else -metal_size
        via_stacks.append(ref)
        stack = gf.get_cell(via_stack)(size=(via_stack_size[0], via_stack_size[1]))
        via_stack_top = c << stack
        via_stack_top.x = xi
        via_stack_top.ymin = heater_gap + width / 2 + via_stack_gap
        via_stack_bot = c << stack
        via_stack_bot.x = xi
        via_stack_bot.ymax = -(heater_gap + width / 2 + via_stack_gap)
    via_stack_top.movex(xoffset_tip2)
    via_stack_bot.movex(xoffset_tip2)
    rail = length + metal_size
    top_component = c << _sized(via_stack_metal, rail, metal_size)
    bot_component = c << _sized(via_stack_metal, rail, metal_size)
    bot_component.xmin = via_stacks[0].xmin
    top_component.xmin = via_stacks[0].xmin
    top_component.ymin = via_stacks[0].ymax
    bot_component.ymax = via_stacks[1].ymin
    c.add_ports(top_component.ports, prefix="top_")
    c.add_ports(bot_component.ports, prefix="bot_")
    for prefix in ("top_", "bot_"):
        c.add_pin(
            prefix[:-1], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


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
    *,
    straight_heater_doped_rib: gt.ComponentSpecOrComponent,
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
    if cross_section is None:
        cross_section = strip_heater_doped()
    c = gf.Component("straight_heater_doped_strip")
    c.add_ports(
        (
            c
            << gf.get_cell(straight_heater_doped_rib)(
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
            )
        ).ports
    )
    for prefix in ("top_", "bot_"):
        c.add_pin(
            prefix[:-1], [name for name in c.ports.names() if name.startswith(prefix)]
        )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
