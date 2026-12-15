"""mems.bolometer: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.mems._helpers import _box

__all__ = ["bolometer"]


def bolometer(
    absorber_width: float = 20.0,
    absorber_length: float = 20.0,
    leg_width: float = 0.5,
    leg_length: float = 15.0,
    n_legs: int = 4,
    pad_width: float = 5.0,
    pad_length: float = 5.0,
    layer: gt.LayerSpec = "WG",
    port_type: str = "electrical",
) -> gf.Component:
    """Returns a bolometer thermal detector.

    A central absorber rectangle with thin L-shaped support legs extending
    outward to anchor pads distributed around the perimeter.

    Args:
        absorber_width: width of the central absorber.
        absorber_length: length of the central absorber.
        leg_width: width of each support leg.
        leg_length: length of each support leg.
        n_legs: number of support legs (distributed around perimeter).
        pad_width: width of each anchor pad.
        pad_length: length of each anchor pad.
        layer: layer spec.
        port_type: port type for electrical ports.

    Notes:
        A square absorber held by `n_legs` legs spread round it, each ending
        in a pad with a port `e<i>`.
    """
    c = gf.Component("bolometer")
    lay = get_layer(layer)
    ahw, ahl = absorber_width / 2, absorber_length / 2
    _box(c, lay, -ahl, -ahw, ahl, ahw)
    lhw = leg_width / 2
    for i in range(n_legs):
        angle = 2 * np.pi * i / n_legs
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        if abs(cos_a) < 1e-10:
            attach_x, attach_y = 0.0, ahw * np.sign(sin_a)
        elif abs(sin_a) < 1e-10:
            attach_x, attach_y = ahl * np.sign(cos_a), 0.0
        else:
            tx, ty = ahl / abs(cos_a), ahw / abs(sin_a)
            if tx < ty:
                attach_x, attach_y = ahl * np.sign(cos_a), tx * sin_a
            else:
                attach_x, attach_y = ty * cos_a, ahw * np.sign(sin_a)
        if abs(cos_a) >= abs(sin_a):
            sign = np.sign(cos_a)
            end_x = attach_x + sign * leg_length
            _box(c, lay, attach_x, attach_y - lhw, end_x, attach_y + lhw)
            pad_cx = end_x + sign * pad_length / 2
            _box(
                c,
                lay,
                pad_cx - pad_length / 2,
                attach_y - pad_width / 2,
                pad_cx + pad_length / 2,
                attach_y + pad_width / 2,
            )
            electrical_port(
                c,
                f"e{i + 1}",
                pad_cx + sign * pad_length / 2,
                attach_y,
                0 if sign > 0 else 180,
                pad_width,
                lay,
                port_type,
            )
        else:
            sign = np.sign(sin_a)
            end_y = attach_y + sign * leg_length
            _box(c, lay, attach_x - lhw, attach_y, attach_x + lhw, end_y)
            pad_cy = end_y + sign * pad_width / 2
            _box(
                c,
                lay,
                attach_x - pad_length / 2,
                pad_cy - pad_width / 2,
                attach_x + pad_length / 2,
                pad_cy + pad_width / 2,
            )
            electrical_port(
                c,
                f"e{i + 1}",
                attach_x,
                pad_cy + sign * pad_width / 2,
                90 if sign > 0 else 270,
                pad_length,
                lay,
                port_type,
            )
    for name in c.ports.names():
        c.add_pin(name, [name])
    return c
