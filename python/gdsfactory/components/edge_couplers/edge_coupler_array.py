import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "edge_coupler_array",
    "edge_coupler_array_with_loopback",
    "edge_coupler_silicon",
]


@gf.cell(symbol="taper")
def edge_coupler_silicon(
    length: float = 100.0,
    width1: float = 0.5,
    width2: float = 0.2,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    port_names: tuple[str, str] = ("o1", "o2"),
    port_types: tuple[str, str] = ("optical", "edge_coupler"),
    with_two_ports: bool = True,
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
    return cf.edge_coupler_silicon(
        length=length,
        width1=width1,
        width2=width2,
        cross_section=cross_section,
        port_names=port_names,
        port_types=port_types,
        with_two_ports=with_two_ports,
        taper="taper",
    )


@gf.cell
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
    return cf.edge_coupler_array(
        n=n,
        pitch=pitch,
        x_reflection=x_reflection,
        edge_coupler=edge_coupler,
        text=text,
        text_offset=text_offset,
        text_rotation=text_rotation,
    )


@gf.cell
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
    return cf.edge_coupler_array_with_loopback(
        cross_section=cross_section,
        n=n,
        pitch=pitch,
        x_reflection=x_reflection,
        radius=radius,
        edge_coupler=edge_coupler,
        text=text,
        text_offset=text_offset,
        text_rotation=text_rotation,
        edge_coupler_array="edge_coupler_array",
        bend_euler=gf.c.bend_euler,
        straight=gf.c.straight,
    )
