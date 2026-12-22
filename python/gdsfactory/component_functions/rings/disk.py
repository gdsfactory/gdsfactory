"""rings.disk: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import layer_name
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["disk", "disk_heater"]


def disk(
    radius: float = 10.0,
    gap: float = 0.2,
    wrap_angle_deg: float = 180.0,
    parity: int = 1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    bend_circular: gt.ComponentSpecOrComponent,
    circle: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
    cross_section = gf.get_cross_section(cross_section)
    if parity not in (1, -1):
        raise ValueError("parity must be 1 or -1")
    if wrap_angle_deg < 0.0 or wrap_angle_deg > 180.0:
        raise ValueError("wrap_angle_deg must be between 0.0 and 180.0")
    c = gf.Component("disk")
    layer, width = core(cross_section)
    r_bend = radius + width / 2.0 + gap
    theta = math.radians(wrap_angle_deg * 0.5)
    size_x = r_bend * math.sin(theta)
    dy = r_bend - r_bend * math.cos(theta)
    bus_length = max(4.0 * size_x, 2.0 * r_bend)
    refs = []
    middle = None
    if wrap_angle_deg != 0:
        bend_factory = gf.get_cell(bend_circular)
        arcs: dict[float, gf.Component] = {}

        # gdsfactory extrudes arcs turning right; that is a circular bend
        # turning left, mirrored.
        def right_arc(angle: float) -> gf.Instance:
            arc = arcs.get(angle)
            if arc is None:
                arc = arcs[angle] = bend_factory(
                    radius=r_bend, angle=angle, cross_section=cross_section
                )
            return (c << arc).mirror_y()

        bend_in = right_arc(wrap_angle_deg / 2.0)
        middle = right_arc(wrap_angle_deg).rotate(180 + wrap_angle_deg / 2.0)
        bend_in.connect("o2", middle["o2"])
        bend_out = right_arc(wrap_angle_deg / 2.0).connect(
            "o2", middle["o1"], mirror=True
        )
        refs += [bend_in, middle, bend_out]
    run = gf.get_cell(straight)(
        length=(bus_length - 4 * size_x) / 2.0, cross_section=cross_section
    )
    left = c << run
    right = c << run
    if middle is not None:
        left.connect("o2", bend_in["o1"])
        right.connect("o1", bend_out["o1"])
    else:
        left.connect("o2", right["o1"])
    disc = c << gf.get_cell(circle)(radius=radius, layer=layer_name(layer))
    if middle is not None:
        dx = (middle["o1"].x + middle["o2"].x) / 2.0
        disc.move((dx, left["o2"].y - 2 * dy + r_bend))
    else:
        x, y = left["o2"].center
        disc.move((x, y + r_bend))
    refs += [left, right, disc]
    if parity == -1:
        for ref in refs:
            ref.rotate(180)
    c.add_port("o1", port=left["o1"])
    c.add_port("o2", port=right["o2"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def disk_heater(
    radius: float = 10.0,
    gap: float = 0.2,
    wrap_angle_deg: float = 180.0,
    parity: int = 1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    heater_layer: gt.LayerSpec = "HEATER",
    via_stack: gt.ComponentSpecOrComponent = "via_stack_heater_mtop",
    heater_width: float = 5.0,
    heater_extent: float = 2.0,
    via_width: float = 10.0,
    port_orientation: float = 90,
    *,
    disk: gt.ComponentSpecOrComponent,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
    cross_section = gf.get_cross_section(cross_section)
    _, width = core(cross_section)
    c = gf.Component("disk_heater")
    disc = c << gf.get_cell(disk)(
        radius=radius,
        gap=gap,
        wrap_angle_deg=wrap_angle_deg,
        parity=parity,
        cross_section=cross_section,
    )
    dx = disc.xmax - disc.xmin
    dy = disc.ymax - disc.ymin
    heater = c << gf.get_cell(rectangle)(
        size=(dx + 2 * heater_extent, heater_width), layer=heater_layer
    )
    heater.x = disc.x
    heater.y = dy / 2 + disc.ymin + (width + gap) / 2
    try:
        via = gf.get_component(via_stack, size=(via_width, via_width))
    except TypeError:
        via = gf.get_component(via_stack, size=(via_width, via_width))
    c1 = c << via
    c2 = c << via
    c1.xmax = heater.xmin
    c1.y = heater.y
    c2.xmin = heater.xmax
    c2.y = heater.y
    c.add_ports(disc.ports)
    for name, ref in (("e1", c1), ("e2", c2)):
        matched = [
            port
            for port in ref.ports
            if port_orientation is None or port.orientation == port_orientation
        ]
        for index, port in enumerate(matched):
            c.add_port(name if len(matched) == 1 else f"{name}_{index}", port=port)
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
