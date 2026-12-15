import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.shapes.rectangle import rectangle
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.shapes.bbox import bbox_to_points


@gf.cell
def bbox(component="rectangle", layer="WG", top=0.0, bottom=0.0, left=0.0, right=0.0):
    """Returns bounding box rectangle from coordinates.

    Args:
        component: component or instance to get bbox from.
        layer: for bbox.
        top: north offset.
        bottom: south offset.
        left: west offset.
        right: east offset.

    Notes:
        A rectangle around `component`'s bounds, grown by `top`/`bottom`/`left`/
        `right`, on `layer`. gdsfactory9 takes the component and layer as required
        parameters; here they default to a `rectangle` on `WG`.
    """
    return cf.bbox(
        component=component, layer=layer, top=top, bottom=bottom, left=left, right=right
    )
