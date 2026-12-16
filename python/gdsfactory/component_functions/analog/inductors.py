"""analog.inductors: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import sweep
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.xsections import metal_routing

__all__ = ["inductor"]


def inductor(
    width: float = 2.0,
    space: float = 2.1,
    diameter: float = 25.35,
    resistance: float = 0.5777,
    inductance: float = 33.303e-12,
    turns: int = 1,
    layer_metal: gt.LayerSpec = "M3",
    layer_inductor: gt.LayerSpec = "M1",
    layer_metal_pin: gt.LayerSpec = "WG_PIN",
    layers_no_fill: tuple[str, str] = ("DEVREC", "NO_TILE_SI"),
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Create a 2-turn inductor.

    Args:
        width: Width of the inductor trace in micrometers.
        space: Space between turns in micrometers.
        diameter: Inner diameter in micrometers.
        resistance: Resistance in ohms.
        inductance: Inductance in henries.
        turns: Number of turns (default 1 for inductor2).
        layer_metal: Layer for the metal trace.
        layer_inductor: Layer for the inductor region.
        layer_metal_pin: Layer for the metal pins.
        layers_no_fill: Layers to exclude from fill.

    Returns:
        Component with inductor layout.

    Notes:
        A one-turn octagonal inductor of `diameter`: an octagon of `width`
        metal open at the bottom, two leads down to ports `P1` and `P2`, an
        inductor-marker octagon round it (also on the `layers_no_fill`,
        `DEVREC` and `NO_TILE_SI` by default) and pin squares at the leads'
        feet. `resistance`, `inductance` and `turns` are recorded as metadata.
        The winding's ends are ports `o1` and `o2`.
    """
    grid = 0.01
    w = round(width / (2 * grid)) * 2 * grid
    s = round(space / grid) * grid
    d = round(diameter / (2 * grid)) * 2 * grid
    r = d / 2 + s
    centre_y = 3 * r
    eighth = math.radians(45)
    points = [(space / 2, centre_y - r * math.cos(eighth / 2))]
    for i in range(-2, 6):
        angle = i * eighth + eighth / 2
        points.append((r * math.cos(angle), r * math.sin(angle) + centre_y))
    points.append((-space / 2, centre_y - r * math.cos(eighth / 2)))
    c = gf.Component("inductor")
    start = round(
        math.degrees(
            math.atan2(points[1][1] - points[0][1], points[1][0] - points[0][0])
        ),
        6,
    )
    end = round(
        math.degrees(
            math.atan2(points[-1][1] - points[-2][1], points[-1][0] - points[-2][0])
        ),
        6,
    )
    sweep(
        c,
        points,
        metal_routing(width=w, layer=layer_metal),
        start,
        end,
        ports=("o1", "o2"),
    )
    length = 2 * r + s
    lead = gf.get_cell(rectangle)(size=(s, length), layer=layer_metal)
    (c << lead).move((-s - s / 2, 0))
    (c << lead).move((s - s / 2, 0))
    metal = get_layer(layer_metal)
    c.add_port("P1", -s, s, 270, gf.rect(metal, s))
    c.add_port("P2", s, s, 270, gf.rect(metal, s))
    r_outer = (d / 2 + length) / math.cos(eighth / 2)
    octagon = [
        (
            r_outer * math.cos(i * eighth + eighth / 2),
            r_outer * math.sin(i * eighth + eighth / 2) + centre_y,
        )
        for i in range(8)
    ]
    c.add_polygon(octagon, get_layer(layer_inductor))
    for layer in layers_no_fill:
        c.add_polygon(octagon, get_layer(layer))
    pin = gf.get_cell(rectangle)(size=(s, s), layer=layer_metal_pin)
    (c << pin).move((s / 2, 0))
    (c << pin).move((-s - s / 2, 0))
    c.info["resistance"] = resistance
    c.info["inductance"] = inductance
    c.info["model"] = "inductor2"
    c.info["turns"] = turns
    c.info["width"] = width
    c.info["space"] = space
    c.info["diameter"] = diameter
    return c
