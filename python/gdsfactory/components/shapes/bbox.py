import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.component_functions.shapes.bbox import bbox_to_points

__all__ = ["bbox", "bbox_to_points"]


@gf.cell
def bbox(
    component: gt.ComponentSpecOrComponent = "rectangle",
    layer: gt.LayerSpec = "WG",
    top: float = 0.0,
    bottom: float = 0.0,
    left: float = 0.0,
    right: float = 0.0,
) -> gf.Component:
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
