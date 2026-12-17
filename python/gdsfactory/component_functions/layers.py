"""Layer names, as gdsfactory9's generic PDK numbers them.

A cell takes a layer by name (`layer="WG"`) and resolves it in the **build's
context**: a foundry project's own map wins, so a library cell
called from it draws that project's numbers rather than the generic ones. `LAYERS`
is gdsfactory10's own (generic) map, the fallback when the build names no project - a
library must not freeze its own process numbers.

"""

from gdsfactory.typings import LayerSpec

__all__ = ["LAYERS", "get_layer", "layer_name"]

from gdsfactory.gpdk._layers import LAYERS


def get_layer(name: LayerSpec) -> tuple[int, int]:
    """The `(layer, datatype)` pair a layer name stands for in the build's
    context, or a pair passed through."""
    if isinstance(name, (tuple, list)) and len(name) == 2:
        return int(name[0]), int(name[1])
    from gdsfactory._context import layers as current_layers

    layers = current_layers()
    try:
        return layers.get_layer(name)
    except (KeyError, ValueError):
        raise ValueError(
            f"unknown layer {name!r}; known: {', '.join(layers.names())}"
        ) from None


def layer_name(pair: tuple[int, int]) -> str:
    """The first name the build's context gives a `(layer, datatype)` pair.

    Falls back to gdsfactory10's own map for a pair no project names.
    """
    from gdsfactory._context import layers as current_layers

    name = current_layers().get_layer_name(pair)
    if name:
        return name
    return next(name for name, value in LAYERS.items() if value == tuple(pair))
