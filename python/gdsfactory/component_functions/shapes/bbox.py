"""shapes.bbox: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import TYPE_CHECKING, Protocol

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

if TYPE_CHECKING:
    from typing_extensions import TypeIs


__all__ = ["bbox", "bbox_to_points"]


class _Box(Protocol):
    left: float
    bottom: float
    right: float
    top: float


def _is_box(bbox: object) -> "TypeIs[_Box]":
    return hasattr(bbox, "left")


def bbox_to_points(
    bbox: _Box
    | tuple[float, float, float, float]
    | tuple[tuple[float, float], tuple[float, float]],
    top: float = 0.0,
    bottom: float = 0.0,
    left: float = 0.0,
    right: float = 0.0,
) -> list[tuple[float, float]]:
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
    if _is_box(bbox):
        xmin, ymin, xmax, ymax = bbox.left, bbox.bottom, bbox.right, bbox.top
    elif len(bbox) == 2:
        (xmin, ymin), (xmax, ymax) = bbox
    else:
        xmin, ymin, xmax, ymax = bbox
    return [
        (xmin - left, ymin - bottom),
        (xmax + right, ymin - bottom),
        (xmax + right, ymax + top),
        (xmin - left, ymax + top),
    ]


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
