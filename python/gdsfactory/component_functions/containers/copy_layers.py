"""containers.copy_layers: gdsfactory-compatible cells rebuilt with gdsfactory10."""


import gdsfactory as gf

from gdsfactory.component_functions.shapes.cross import cross


def copy_layers(factory="cross", layers=((1, 0), (2, 0)), flatten=False):
    """Returns a component with the geometry copied in different layers.

    Args:
        factory: component spec.
        layers: iterable of layers.
        flatten: flatten the result.

    Notes:
        `factory` copied onto each of `layers` (default `(1, 0)`, `(2, 0)`);
        `flatten` bakes the copies in.
    """
    c = gf.Component("copy_layers")
    for layer in layers:
        c << gf.get_component(factory, layer=layer)
    if flatten:
        c.flatten()
    return c
