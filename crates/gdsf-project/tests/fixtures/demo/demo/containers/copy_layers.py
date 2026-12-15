import gdsfactory as gf
from gdsfactory.component_functions.shapes.cross import cross
import gdsfactory.component_functions as cf


@gf.cell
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
    return cf.copy_layers(factory=factory, layers=layers, flatten=flatten)
