"""shapes.bbox: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.shapes.rectangle import rectangle


def bbox_to_points(bbox, top=0.0, bottom=0.0, left=0.0, right=0.0):
    """Returns bounding box rectangle with offsets.

    Args:
        bbox: DBbox.
        top: north offset.
        bottom: south offset.
        left: west offset.
        right: east offset.

    Notes:
        `bbox`'s four corner points, each side grown by its offset
        (gdsfactory9's `bbox_to_points`). `bbox` is a box with
        `left`/`bottom`/`right`/`top` (a `kdb.DBox`) or a
        `((xmin, ymin), (xmax, ymax))` / `(xmin, ymin, xmax, ymax)` pair.
    """
    if hasattr(bbox, "left"):
        xmin, ymin, xmax, ymax = bbox.left, bbox.bottom, bbox.right, bbox.top
    elif len(bbox) == 2 and isinstance(bbox[0], (tuple, list)):
        (xmin, ymin), (xmax, ymax) = bbox
    else:
        xmin, ymin, xmax, ymax = bbox
    return [
        (xmin - left, ymin - bottom),
        (xmax + right, ymin - bottom),
        (xmax + right, ymax + top),
        (xmin - left, ymax + top),
    ]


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

    component = gf.get_component(component)

    c = gf.Component("bbox")
    if isinstance(component, str) or callable(component):
        component = gf.get_component(component)
    # gdsfactory's `bbox` draws only the box; it does not reference the component.
    c.add_polygon(
        bbox_to_points(component.bbox, top=top, bottom=bottom, left=left, right=right),
        get_layer(layer),
    )
    return c
