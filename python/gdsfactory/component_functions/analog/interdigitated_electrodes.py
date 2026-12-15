"""analog.interdigitated_electrodes: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer

__all__ = ["interdigitated_electrodes"]


def interdigitated_electrodes(
    n_fingers: int = 10,
    finger_width: float = 0.5,
    finger_length: float = 10.0,
    finger_gap: float = 0.5,
    bus_width: float = 2.0,
    bus_length: float | None = 0.0,
    layer: gt.LayerSpec = "MTOP",
    port_type: str = "electrical",
) -> gf.Component:
    """Interdigitated electrode pattern.

    Two horizontal bus bars (top and bottom) with alternating fingers extending
    from each bus toward the opposite one. Fingers from the top bus extend
    downward and fingers from the bottom bus extend upward, interleaving
    with a gap between the finger tips and the opposite bus.

    Args:
        n_fingers: Total number of fingers (split between top and bottom buses).
        finger_width: Width of each finger in um.
        finger_length: Length of each finger in um.
        finger_gap: Gap between adjacent fingers (edge to edge) in um.
        bus_width: Width (height) of each bus bar in um.
        bus_length: Length of each bus bar in um. Defaults to the total width needed to accommodate all fingers.
        layer: Layer specification for all geometry.
        port_type: Port type for electrical ports at bus bar ends.

    Notes:
        Two bus bars with `n_fingers` fingers reaching alternately from each,
        centred on the origin; a port at each end of each bus. `bus_length` 0
        means just longer than the fingers' span.
    """
    pitch = finger_width + finger_gap
    span = n_fingers * finger_width + (n_fingers - 1) * finger_gap
    bus_length = bus_length or span + 2 * finger_gap
    top_bottom = finger_length + finger_gap / 2
    top_top = top_bottom + bus_width
    bottom_top = -top_bottom
    bottom_bottom = bottom_top - bus_width
    c = gf.Component("interdigitated_electrodes")
    lay = get_layer(layer)
    half = bus_length / 2
    c.add_rectangle(lay, -half, bottom_bottom, half, bottom_top)
    c.add_rectangle(lay, -half, top_bottom, half, top_top)
    x_start = -span / 2 + finger_width / 2
    for i in range(n_fingers):
        x = x_start + i * pitch
        if i % 2 == 0:
            c.add_rectangle(
                lay,
                x - finger_width / 2,
                bottom_top,
                x + finger_width / 2,
                bottom_top + finger_length,
            )
        else:
            c.add_rectangle(
                lay,
                x - finger_width / 2,
                top_bottom - finger_length,
                x + finger_width / 2,
                top_bottom,
            )
    for name, x, y, angle in (
        ("bot_left", -half, (bottom_bottom + bottom_top) / 2, 180),
        ("bot_right", half, (bottom_bottom + bottom_top) / 2, 0),
        ("top_left", -half, (top_bottom + top_top) / 2, 180),
        ("top_right", half, (top_bottom + top_top) / 2, 0),
    ):
        electrical_port(c, name, x, y, angle, bus_width, lay, port_type)
    c.add_pin("bot", ["bot_left", "bot_right"])
    c.add_pin("top", ["top_left", "top_right"])
    return c
