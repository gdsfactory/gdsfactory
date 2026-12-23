"""edge_couplers.edge_coupler_array: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.routing as routing
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import add_clockwise

__all__ = [
    "edge_coupler_array",
    "edge_coupler_array_with_loopback",
    "edge_coupler_silicon",
]


def edge_coupler_silicon(
    length: float = 100.0,
    width1: float = 0.5,
    width2: float = 0.2,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    port_names: tuple[str, str] = ("o1", "o2"),
    port_types: tuple[str, str] = ("optical", "edge_coupler"),
    with_two_ports: bool = True,
    *,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Edge coupler for silicon photonics.

    Args:
        length: length of the taper.
        width1: width1 of the taper.
        width2: width2 of the taper.
        cross_section: cross_section spec.
        port_names: tuple with port names.
        port_types: tuple with port types.
        with_two_ports: add two ports.

    Notes:
        An inverse taper to the chip edge: `width1` at `o1` down to a `width2`
        tip at `o2`.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("edge_coupler_silicon")
    ref = c << gf.get_cell(taper)(
        length=length,
        width1=width1,
        width2=width2,
        cross_section=cross_section,
        port_names=port_names,
        port_types=port_types,
        with_two_ports=with_two_ports,
    )
    c.add_ports(ref.ports)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def edge_coupler_array(
    n: int = 5,
    pitch: float = 127.0,
    x_reflection: bool = False,
    edge_coupler: gt.ComponentSpecOrComponent = "edge_coupler_silicon",
    text: gt.ComponentSpecOrComponent | None = "text_rectangular",
    text_offset: tuple[float, float] = (10.0, 20.0),
    text_rotation: float = 0.0,
) -> gf.Component:
    """Fiber array edge coupler based on an inverse taper.

    Each edge coupler adds a ruler for polishing.

    Args:
        n: number of channels.
        pitch: Fiber pitch.
        x_reflection: horizontal mirror.
        edge_coupler: edge coupler spec.
        text: text spec.
        text_offset: from edge coupler.
        text_rotation: text rotation in degrees.

    Notes:
        `n` edge couplers `pitch` apart up y, each numbered by a
        `text_rectangular` label when `text` is given; their optical ports named
        clockwise.
    """
    c = gf.Component("edge_coupler_array")
    coupler = gf.get_component(edge_coupler)
    ports = []
    label_component = label_factory = None
    label_spec = None
    if text:
        if isinstance(text, gf.Component):
            label_component = text
        elif isinstance(text, dict):
            label_spec = text
        else:
            label_factory = gf.get_cell(text)
    offset_x, offset_y = text_offset
    for i in range(n):
        ref = c << coupler
        ref.y = i * pitch
        if x_reflection:
            ref.mirror()
        ports.append(ref["o1"])
        if label_factory is not None:
            label = c << label_factory(text=str(i + 1))
        elif label_component is not None:
            label = c << label_component
        elif label_spec is not None:
            label = c << gf.get_component(label_spec, text=str(i + 1))
        else:
            continue
        label.rotate(text_rotation)
        label.movex(offset_x)
        label.movey(i * pitch + offset_y)
    add_clockwise(c, ports)
    return c


def edge_coupler_array_with_loopback(
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    n: int = 8,
    pitch: float = 127.0,
    x_reflection: bool = False,
    radius: float | None = 10.0,
    edge_coupler: gt.ComponentSpecOrComponent = "edge_coupler_silicon",
    text: gt.ComponentSpecOrComponent | None = "text_rectangular",
    text_offset: tuple[float, float] = (0.0, 10.0),
    text_rotation: float = 0.0,
    *,
    edge_coupler_array: gt.ComponentSpecOrComponent,
    bend_euler: gt.ComponentFactory,
    straight: gt.ComponentFactory,
) -> gf.Component:
    """Fiber array edge coupler.

    Args:
        cross_section: spec.
        n: number of channels.
        pitch: Fiber pitch (um).
        x_reflection: horizontal mirror.
        radius: bend radius loopback (um).
        edge_coupler: edge coupler.
        text: Optional text spec.
        text_offset: x, y.
        text_rotation: text rotation in degrees.

    Notes:
        An `edge_coupler_array` with the outermost pair of its facing ports
        joined by a route at each end; the middle ports are exposed.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("edge_coupler_array_with_loopback")
    ref = c << gf.get_cell(edge_coupler_array)(
        n=n,
        pitch=pitch,
        x_reflection=x_reflection,
        edge_coupler=edge_coupler,
        text=text,
        text_offset=text_offset,
        text_rotation=text_rotation,
    )
    ports = [ref.ports[f"o{i}"] for i in range(1, n + 1)]
    facing = [p for p in ports if round(p.angle) % 360 == (0 if x_reflection else 180)]
    p1, p2, p3, p4 = facing[0], facing[1], facing[-2], facing[-1]
    routing.route_single(
        c,
        p1,
        p2,
        bend=bend_euler,
        straight=straight,
        cross_section=cross_section,
        radius=radius,
    )
    routing.route_single(
        c,
        p4,
        p3,
        bend=bend_euler,
        straight=straight,
        cross_section=cross_section,
        radius=radius,
    )
    middle = [
        p for p in facing if p is not p1 and p is not p2 and p is not p3 and p is not p4
    ]
    add_clockwise(c, middle)
    return c
