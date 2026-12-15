"""containers.copy_layers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["copy_layers"]


def copy_layers(
    factory: gt.ComponentSpecOrComponent = "cross",
    layers: Sequence[gt.LayerSpec] = ((1, 0), (2, 0)),
    flatten: bool = False,
) -> gf.Component:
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
