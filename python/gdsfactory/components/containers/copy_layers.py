from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["copy_layers"]


@gf.cell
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
    return cf.copy_layers(factory=factory, layers=layers, flatten=flatten)
