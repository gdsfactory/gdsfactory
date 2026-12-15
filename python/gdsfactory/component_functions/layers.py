"""Layer names, as gdsfactory9's generic PDK numbers them.

A cell takes a layer by name (`layer="WG"`) and resolves it in the **build's
context**: a foundry project's own map wins, so a library cell
called from it draws that project's numbers rather than the generic ones. `LAYERS`
is gdsfactory10's own (generic) map, the fallback when the build names no project - a
library must not freeze its own process numbers.

"""

from gdsfactory.typings import LayerSpec

__all__ = ["LAYERS", "get_layer", "layer_name"]

LAYERS = {
    "WG": (1, 0),
    "SLAB150": (2, 0),
    "SLAB90": (3, 0),
    "DEEP_ETCH": (3, 6),
    "WGN": (34, 0),
    "NPP": (24, 0),
    "PPP": (25, 0),
    "VIAC": (40, 0),
    "M1": (41, 0),
    "VIA2": (43, 0),
    "VIA1": (44, 0),
    "VIA3": (48, 0),
    "M2": (45, 0),
    "HEATER": (47, 0),
    "M3": (49, 0),
    "MTOP": (49, 0),
    "M3_ABSTRACT": (49, 1),
    "SHALLOW_ETCH": (2, 6),
    "DEEPTRENCH": (4, 0),
    "GE": (5, 0),
    "UNDERCUT": (6, 0),
    "N": (20, 0),
    "P": (21, 0),
    "NP": (22, 0),
    "PP": (23, 0),
    "GEN": (26, 0),
    "GEP": (27, 0),
    "WGN_CLAD": (36, 0),
    "PADOPEN": (46, 0),
    "FLOORPLAN": (64, 0),
    "TEXT": (66, 0),
    "PADDING": (67, 0),
    "DEVREC": (68, 0),
    "NO_TILE_SI": (71, 0),
    "DICING": (100, 0),
    "MONITOR": (101, 0),
    "WGCLAD": (111, 0),
    "WAFER": (999, 0),
    "PORT": (1, 10),
    "WG_PIN": (1, 10),
    "M4": (53, 0),
    "TE": (203, 0),
    "TM": (204, 0),
}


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
