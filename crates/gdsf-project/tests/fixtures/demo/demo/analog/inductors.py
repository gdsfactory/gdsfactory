#: `spiral_inductor` is implemented at `gdsfactory.components.spirals.spiral_inductor`
#: (its gdsfactory9 home); re-export it lazily so importing this module does not
#: pull the whole spirals category.
__all__ = ["spiral_inductor"]


def __getattr__(name: str):
    if name == "spiral_inductor":
        from gdsfactory.components.spirals.spiral_inductor import spiral_inductor

        return spiral_inductor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


import math
import gdsfactory as gf
from gdsfactory.component_functions._geometry import sweep
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.shapes.rectangle import rectangle
from gdsfactory.component_functions.xsections import metal_routing
import gdsfactory.component_functions as cf

@gf.cell
def inductor(
    width=2.0,
    space=2.1,
    diameter=25.35,
    resistance=0.5777,
    inductance=33.303e-12,
    turns=1,
    layer_metal='M3',
    layer_inductor='M1',
    layer_metal_pin='WG_PIN',
    layers_no_fill=('DEVREC', 'NO_TILE_SI'),
):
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
        The winding's ends are ports `e1` and `e2`.
    """
    return cf.inductor(width=width, space=space, diameter=diameter, resistance=resistance, inductance=inductance, turns=turns, layer_metal=layer_metal, layer_inductor=layer_inductor, layer_metal_pin=layer_metal_pin, layers_no_fill=layers_no_fill, rectangle="rectangle")
