"""superconductors.optimal_hairpin: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from typing import Any

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.snap import snap_to_grid

__all__ = ["optimal_hairpin"]


def _snap(values: Any) -> Any:
    """gdsfactory9's `snap_to_grid` at 1 nm (round half up, not numpy's
    ties-to-even), so a half-dbu point lands where gdsfactory9 lands it."""
    return snap_to_grid(values).tolist()


def _snap_port(value: Any) -> float:
    """The grid point a port centre takes: kfactory rounds the dbu value with
    ties away from zero, where `snap_to_grid` rounds them up, so a negative
    half-dbu port lands one dbu below its `snap_to_grid` result."""
    scaled = value * 1000.0
    return (
        math.floor(scaled + 0.5) if scaled >= 0 else math.ceil(scaled - 0.5)
    ) / 1000.0


def optimal_hairpin(
    width: float = 0.2,
    pitch: float = 0.6,
    length: float = 10.0,
    turn_ratio: float = 4.0,
    num_pts: int = 50,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns an optimally-rounded hairpin geometry, with a 180 degree turn.

    based on phidl.geometry

    Args:
        width: Width of the hairpin leads.
        pitch: Distance between the two hairpin leads. Must be greater than width.
        length: Length of the hairpin from the connectors to the opposite end of the curve.
        turn_ratio: int or float Specifies how much of the hairpin is dedicated to the 180 degree turn. A turn_ratio of 10 will result in 20% of the hairpin being comprised of the turn.
        num_pts: Number of points constituting the 180 degree turn.
        layer: Specific layer(s) to put polygon geometry on.

    Notes:
        Hairpin pitch must be greater than width.

        Optimal structure from <https://doi.org/10.1103/PhysRevB.84.174510>
        Clem, J., & Berggren, K. (2011). Geometry-dependent critical currents in
        superconducting nanocircuits. Physical Review B, 84(17), 1-27.

    Notes:
        A hairpin of two `width` wires `pitch` apart, `length` long, whose turn
        follows the optimal curve; ports `e1` and `e2` at the open ends.
    """
    a = (pitch + width) / 2
    y = -(pitch - width) / 2
    x = -pitch
    dl = width / (num_pts * 2)
    n = 0
    xpts, ypts = [x], [y]
    while y < 0 and n < 1e6:
        w = np.sqrt(1 - np.exp(np.pi * (x + 1j * y) / a))
        wx, wy = np.real(w), np.imag(w)
        wx = wx / np.sqrt(wx**2 + wy**2)
        wy = wy / np.sqrt(wx**2 + wy**2)
        x, y = x + wx * dl, y + wy * dl
        xpts.append(x)
        ypts.append(y)
        n += 1
    ypts[-1] = 0
    step = len(xpts) // num_pts
    xpts = xpts[::-step][::-1]
    ypts = ypts[::-step][::-1]
    xpts.append(xpts[-1] + turn_ratio * width)
    ypts.append(0)
    xpts.append(xpts[-1])
    ypts.append(-a)
    xpts.append(xpts[0])
    ypts.append(-a)
    xpts.append(max(xpts) - length)
    ypts.append(-a)
    xpts.append(xpts[-1])
    ypts.append(-a + width)
    xpts.append(xpts[0])
    ypts.append(ypts[0])
    xs, ys = _snap(xpts), _snap(ypts)
    c = gf.Component("optimal_hairpin")
    lay = get_layer(layer)
    c.add_polygon(list(zip(xs, ys)), lay)
    c.add_polygon([(px, -py) for px, py in zip(xs, ys)], lay)
    x_ports = _snap_port(float(min(xs)))
    y_ports = -a + width / 2
    electrical_port(c, "e1", x_ports, _snap_port(-y_ports), 180, width, lay)
    electrical_port(c, "e2", x_ports, _snap_port(y_ports), 180, width, lay)
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
