"""microfluidics.meander_channel: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.microfluidics._helpers import _ports

__all__ = ["meander_channel"]


def meander_channel(
    channel_width: float = 1.0,
    n_turns: int = 5,
    turn_spacing: float = 5.0,
    straight_length: float = 20.0,
    reservoir_length: float = 5.0,
    reservoir_height: float = 5.0,
    layer: gt.LayerSpec = "WG",
    port_type: str | None = "optical",
) -> gf.Component:
    """Returns a microfluidic meander (serpentine) channel.

    Builds a series of connected rectangles forming a serpentine path.
    Starts from the left, goes right for straight_length, turns up/down
    by turn_spacing, goes back left, and repeats for n_turns.
    Rectangular reservoirs are added at the inlet and outlet when
    reservoir_length > 0.

    Args:
        channel_width: width of the channel.
        n_turns: number of straight segments (horizontal passes).
        turn_spacing: center-to-center vertical spacing between passes.
        straight_length: length of each horizontal segment.
        reservoir_length: length of the reservoirs at inlet/outlet.
        reservoir_height: height of the reservoirs at inlet/outlet.
        layer: layer spec.
        port_type: None, optical, or electrical.

    Notes:
        A channel meandering up in `n_turns` runs of `straight_length`, with a
        rectangular reservoir at each end.
    """
    c = gf.Component("meander_channel")
    lay = get_layer(layer)
    hw = channel_width / 2
    x = y = 0.0
    for i in range(n_turns):
        x_end = x + straight_length if i % 2 == 0 else x - straight_length
        c.add_rectangle(lay, min(x, x_end), y - hw, max(x, x_end), y + hw)
        x = x_end
        if i < n_turns - 1:
            c.add_rectangle(lay, x - hw, y - hw, x + hw, y + turn_spacing + hw)
            y += turn_spacing
    east = (n_turns - 1) % 2 == 0
    if reservoir_length > 0:
        rh = reservoir_height / 2
        c.add_rectangle(lay, -reservoir_length, -rh, 0, rh)
        x0, x1 = (x, x + reservoir_length) if east else (x - reservoir_length, x)
        c.add_rectangle(lay, x0, y - rh, x1, y + rh)
        inlet = (-reservoir_length, 0, 180, reservoir_height)
        outlet = (
            x + reservoir_length if east else x - reservoir_length,
            y,
            0 if east else 180,
            reservoir_height,
        )
    else:
        inlet = (0.0, 0, 180, channel_width)
        outlet = (x, y, 0 if east else 180, channel_width)
    _ports(c, lay, [inlet, outlet], port_type)
    return c
