import gdsfactory as gf
from gdsfactory import routing
from gdsfactory.component_functions._geometry import add_clockwise
from gdsfactory.component_functions.bends.bend_euler import bend_euler
from gdsfactory.component_functions.tapers.taper import taper
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="taper")
def edge_coupler_silicon(
    length=100.0,
    width1=0.5,
    width2=0.2,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    port_names=("o1", "o2"),
    port_types=("optical", "edge_coupler"),
    with_two_ports=True,
):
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
    n=5,
    pitch=127.0,
    x_reflection=False,
    edge_coupler="edge_coupler_silicon",
    text="text_rectangular",
    text_offset=(10.0, 20.0),
    text_rotation=0.0,
):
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
    n=8,
    pitch=127.0,
    x_reflection=False,
    radius=10.0,
    edge_coupler="edge_coupler_silicon",
    text="text_rectangular",
    text_offset=(0.0, 10.0),
    text_rotation=0.0,
):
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
    )
