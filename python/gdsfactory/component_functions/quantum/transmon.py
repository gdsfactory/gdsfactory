"""quantum.transmon: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.quantum._helpers import _place

__all__ = ["transmon", "transmon_circular"]


def _junction_and_links(
    c: gf.Component,
    junction_width: float,
    junction_height: float,
    pad_gap: float,
    island_half: float,
    layer_junction: gt.LayerSpec,
    layer_metal: gt.LayerSpec,
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> None:
    """The junction at the origin and, when the pads are further out than the
    island, a metal link from each pad to the island."""
    _place(
        c,
        junction_width,
        junction_height,
        layer_junction,
        -junction_width / 2,
        -junction_height / 2,
        rectangle=rectangle,
    )
    if pad_gap / 2 > island_half:
        link = abs(pad_gap / 2 - island_half)
        _place(
            c,
            link,
            junction_height / 2,
            layer_metal,
            -pad_gap / 2,
            -junction_height / 4,
            rectangle=rectangle,
        )
        _place(
            c,
            link,
            junction_height / 2,
            layer_metal,
            island_half,
            -junction_height / 4,
            rectangle=rectangle,
        )


def transmon(
    pad_width: float = 200.0,
    pad_height: float = 100.0,
    pad_gap: float = 6.0,
    junction_width: float = 0.15,
    junction_height: float = 0.3,
    island_width: float = 10.0,
    island_height: float = 4.0,
    layer_metal: gt.LayerSpec = "WG",
    layer_junction: gt.LayerSpec = "SLAB150",
    layer_island: gt.LayerSpec = "WG",
    port_type: str = "electrical",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Creates a transmon qubit with Josephson junction.

    A transmon qubit consists of two capacitor pads connected by a Josephson junction.
    The junction creates an anharmonic oscillator that can be used as a qubit.

    Args:
        pad_width: Width of each capacitor pad in μm.
        pad_height: Height of each capacitor pad in μm.
        pad_gap: Gap between the two pads in μm.
        junction_width: Width of the Josephson junction in μm.
        junction_height: Height of the Josephson junction in μm.
        island_width: Width of the central island in μm.
        island_height: Height of the central island in μm.
        layer_metal: Layer for the metal pads.
        layer_junction: Layer for the Josephson junction.
        layer_island: Layer for the central island.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the transmon geometry.

    Notes:
        A transmon: two pads `pad_gap` apart about an island and a Josephson
        junction; ports `left_pad` and `right_pad` at the pads' outer edges.
    """
    c = gf.Component("transmon")
    _place(
        c,
        pad_width,
        pad_height,
        layer_metal,
        -pad_width - pad_gap / 2,
        -pad_height / 2,
        rectangle=rectangle,
    )
    _place(
        c,
        pad_width,
        pad_height,
        layer_metal,
        pad_gap / 2,
        -pad_height / 2,
        rectangle=rectangle,
    )
    _place(
        c,
        island_width,
        island_height,
        layer_island,
        -island_width / 2,
        -island_height / 2,
        rectangle=rectangle,
    )
    _junction_and_links(
        c,
        junction_width,
        junction_height,
        pad_gap,
        island_width / 2,
        layer_junction,
        layer_metal,
        rectangle=rectangle,
    )
    lay = get_layer(layer_metal)
    electrical_port(
        c, "left_pad", -pad_width - pad_gap / 2, 0, 180, pad_height, lay, port_type
    )
    electrical_port(
        c, "right_pad", pad_width + pad_gap / 2, 0, 0, pad_height, lay, port_type
    )
    return c


def transmon_circular(
    pad_radius: float = 100.0,
    pad_gap: float = 6.0,
    junction_width: float = 0.15,
    junction_height: float = 0.3,
    island_radius: float = 5.0,
    layer_metal: gt.LayerSpec = "WG",
    layer_junction: gt.LayerSpec = "SLAB150",
    layer_island: gt.LayerSpec = "WG",
    port_type: str = "electrical",
    *,
    circle: gt.ComponentSpecOrComponent,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Creates a circular transmon qubit with Josephson junction.

    A circular variant of the transmon qubit with circular capacitor pads.

    Args:
        pad_radius: Radius of each circular capacitor pad in μm.
        pad_gap: Gap between the two pads in μm.
        junction_width: Width of the Josephson junction in μm.
        junction_height: Height of the Josephson junction in μm.
        island_radius: Radius of the central circular island in μm.
        layer_metal: Layer for the metal pads.
        layer_junction: Layer for the Josephson junction.
        layer_island: Layer for the central island.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the circular transmon geometry.

    Notes:
        A `transmon` with round pads and island.
    """
    c = gf.Component("transmon_circular")
    pad = gf.get_cell(circle)(radius=pad_radius, layer=layer_metal)
    (c << pad).move((-pad_radius - pad_gap / 2, 0))
    (c << pad).move((pad_radius + pad_gap / 2, 0))
    c << gf.get_cell(circle)(radius=island_radius, layer=layer_island)
    _junction_and_links(
        c,
        junction_width,
        junction_height,
        pad_gap,
        island_radius,
        layer_junction,
        layer_metal,
        rectangle=rectangle,
    )
    lay = get_layer(layer_metal)
    electrical_port(
        c,
        "left_pad",
        -2 * pad_radius - pad_gap / 2,
        0,
        180,
        2 * pad_radius,
        lay,
        port_type,
    )
    electrical_port(
        c,
        "right_pad",
        2 * pad_radius + pad_gap / 2,
        0,
        0,
        2 * pad_radius,
        lay,
        port_type,
    )
    return c
