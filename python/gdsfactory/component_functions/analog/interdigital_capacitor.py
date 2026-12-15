"""analog.interdigital_capacitor: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from itertools import chain

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer

__all__ = ["interdigital_capacitor"]


def interdigital_capacitor(
    fingers: int = 4,
    finger_length: float = 20.0,
    finger_gap: float = 2.0,
    thickness: float = 5.0,
    layer: gt.LayerSpec = "M1",
) -> gf.Component:
    """Generate an interdigital capacitor component with ports on both ends.

    An interdigital capacitor consists of interleaved metal fingers that create
    a distributed capacitance. This component creates a planar capacitor with
    two sets of interleaved fingers extending from opposite ends.

    See for example Zhu et al., `Accurate circuit model of interdigital
    capacitor and its application to design of new quasi-lumped miniaturized
    filters with suppression of harmonic resonance`, doi: 10.1109/22.826833.

    Note:
        ``finger_length=0`` effectively provides a parallel plate capacitor.
        The capacitance scales approximately linearly with the number of fingers
        and finger length.

    Args:
        fingers: Total number of fingers of the capacitor (must be >= 1).
        finger_length: Length of each finger in μm.
        finger_gap: Gap between adjacent fingers in μm.
        thickness: Thickness of fingers and the base section in μm.
        layer: Layer specification for the capacitor geometry.

    Returns:
        Component: A gdsfactory component with the interdigital capacitor geometry
        and two electrical ports ('e1' and 'e2') on opposing sides.

    Notes:
        Two combs of `fingers` interleaved fingers, ports `e1` west and `e2`
        east.
    """
    if fingers < 1:
        raise ValueError("Must have at least 1 finger")
    t, fl, fg = thickness, finger_length, finger_gap
    width = 2 * t + fl + fg
    height = fingers * t + (fingers - 1) * fg
    left = [
        (0, 0),
        (0, height),
        (t + fl, height),
        (t + fl, height - t),
        (t, height - t),
        *chain.from_iterable(
            (
                (t, height - 2 * i * (t + fg)),
                (t + fl, height - 2 * i * (t + fg)),
                (t + fl, height - 2 * i * (t + fg) - t),
                (t, height - 2 * i * (t + fg) - t),
            )
            for i in range(math.ceil(fingers / 2))
        ),
        (t, 0),
        (0, 0),
    ]
    right = [
        (width, 0),
        (width, height),
        (width - t, height),
        *chain.from_iterable(
            (
                (width - t, height - (1 + 2 * i) * t - (1 + 2 * i) * fg),
                (width - (t + fl), height - (1 + 2 * i) * t - (1 + 2 * i) * fg),
                (width - (t + fl), height - (2 + 2 * i) * t - (1 + 2 * i) * fg),
                (width - t, height - (2 + 2 * i) * t - (1 + 2 * i) * fg),
            )
            for i in range(math.floor(fingers / 2))
        ),
        (width - t, 0),
        (width, 0),
    ]
    c = gf.Component("interdigital_capacitor")
    lay = get_layer(layer)
    c.add_polygon(left, lay)
    c.add_polygon(right, lay)
    electrical_port(c, "e1", 0, height / 2, 180, t, lay)
    electrical_port(c, "e2", width, height / 2, 0, t, lay)
    return c
