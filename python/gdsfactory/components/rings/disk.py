import math
import gdsfactory as gf
from gdsfactory.component_functions.bends.bend_circular import bend_circular
from gdsfactory.component_functions.layers import layer_name
from gdsfactory.component_functions.shapes.circle import circle
from gdsfactory.component_functions.shapes.rectangle import rectangle
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.vias.via_stack import via_stack_heater_mtop
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="ring-single")
def disk(
    radius=10.0,
    gap=0.2,
    wrap_angle_deg=180.0,
    parity=1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Disk Resonator.

    Args:
        radius: disk resonator radius.
        gap: Distance between the bus straight and resonator.
        wrap_angle_deg: Angle in degrees between 0 and 180. determines how much the bus straight wraps along the resonator. 0 corresponds to a straight bus straight. 180 corresponds to a bus straight wrapped around half of the resonator.
        parity: 1 or -1. 1 places the resonator left from the bus straight, -1 places it to the right.
        cross_section: cross_section spec.

    Notes:
        A disk resonator: a `circle` of `radius` beside a bus that wraps
        `wrap_angle_deg` round it, `gap` away. `parity` -1 turns it half round.
    """
    return cf.disk(
        radius=radius,
        gap=gap,
        wrap_angle_deg=wrap_angle_deg,
        parity=parity,
        cross_section=cross_section,
        bend_circular="bend_circular",
        circle="circle",
        straight="straight",
    )


@gf.cell(symbol="disk-heater")
def disk_heater(
    radius=10.0,
    gap=0.2,
    wrap_angle_deg=180.0,
    parity=1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    heater_layer="HEATER",
    via_stack="via_stack_heater_mtop",
    heater_width=5.0,
    heater_extent=2.0,
    via_width=10.0,
    port_orientation=90,
):
    """Disk Resonator with top metal heater.

    Args:
        radius: disk resonator radius.
        gap: Distance between the bus straight and resonator.
        wrap_angle_deg: Angle in degrees between 0 and 180. determines how much the bus straight wraps along the resonator. 0 corresponds to a straight bus straight. 180 corresponds to a bus straight wrapped around half of the resonator.
        parity: 1 or -1. 1 places the resonator left from the bus straight, -1 places it to the right.
        cross_section: cross_section spec.
        heater_layer: layer of the heater.
        via_stack: via stack component.
        heater_width: width of the heater.
        heater_extent: length of heater beyond disk.
        via_width: size of the square via at the end of the heater.
        port_orientation: in degrees.

    Notes:
        A `disk` with a top metal heater over it and a heater via stack at each
        end; `e1`/`e2` are those stacks' north ports.
    """
    return cf.disk_heater(
        radius=radius,
        gap=gap,
        wrap_angle_deg=wrap_angle_deg,
        parity=parity,
        cross_section=cross_section,
        heater_layer=heater_layer,
        via_stack=via_stack,
        heater_width=heater_width,
        heater_extent=heater_extent,
        via_width=via_width,
        port_orientation=port_orientation,
        disk="disk",
        rectangle="rectangle",
    )
