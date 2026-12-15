"""gdsfactory10's mirror of gdsfactory9's ``add_padding.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from gdsfactory._migration import MirrorTypeDivergence

if TYPE_CHECKING:
    from typing import Any

    from gdsfactory.component import Instance
    from gdsfactory.typings import ComponentSpec, Coordinate, LayerSpecs


from functools import partial

from gdsfactory._gdsf import Component
from gdsfactory._migration import mirrors
from gdsfactory.component import container

__all__ = [
    "add_padding",
    "add_padding_container",
    "add_padding_to_size",
    "add_padding_to_size_container",
    "get_padding_points",
]


@mirrors("gdsfactory.add_padding.add_padding")
def add_padding(
    component: ComponentSpec | Component,
    layers: LayerSpecs = ("PADDING",),
    default: float = 50.0,
    top: float | None = None,
    bottom: float | None = None,
    right: float | None = None,
    left: float | None = None,
) -> Component:
    """Add padding layers to a component, as gdsfactory9's.

    Re-modeled: `layers` are `(layer, datatype)` pairs, not string specs (gdsfactory10
    has no PDK), and the default is no layer.

    Args:
        component: to add padding.
        layers: list of layers.
        default: default padding.
        top: north padding in um.
        bottom: south padding in um.
        right: east padding in um.
        left: west padding in um.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_padding import add_padding

        c = gf.Component()
        c << gf.components.straight(length=10)
        add_padding(c, layers=((67, 0),), default=2.0)
        c.plot()
        ```
    """
    from gdsfactory._resolve import get_component

    if not isinstance(component, Component):
        component = get_component(component)
    points = get_padding_points(component, default, top, bottom, right, left)
    from gdsfactory.pdk import get_layer_tuple

    for layer in layers:
        component.add_polygon(points, get_layer_tuple(layer))
    return component


add_padding_container = partial(container, function=add_padding)


@mirrors("gdsfactory.add_padding.add_padding_to_size")
def add_padding_to_size(
    component: ComponentSpec | Component,
    layers: LayerSpecs = ("PADDING",),
    xsize: float | None = None,
    ysize: float | None = None,
    left: float = 0,
    bottom: float = 0,
) -> Component:
    """Grow a component to a size with padding layers, as gdsfactory9's.

    Re-modeled: `layers` are `(layer, datatype)` pairs.

    Args:
        component: to add padding.
        layers: list of layers.
        xsize: x size to fill up in um.
        ysize: y size to fill up in um.
        left: left padding in um to fill up in um.
        bottom: bottom padding in um to fill up in um.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_padding import add_padding_to_size

        c = gf.Component()
        c << gf.components.straight(length=10)
        add_padding_to_size(c, layers=((67, 0),), xsize=20, ysize=10)
        c.plot()
        ```
    """
    from gdsfactory._resolve import get_component

    c = component if isinstance(component, Component) else get_component(component)
    top = abs(ysize - c.ysize) if ysize else 0
    right = abs(xsize - c.xsize) if xsize else 0
    points = [
        (c.xmin - left, c.ymin - bottom),
        (c.xmax + right, c.ymin - bottom),
        (c.xmax + right, c.ymax + top),
        (c.xmin - left, c.ymax + top),
    ]
    from gdsfactory.pdk import get_layer_tuple

    for layer in layers:
        c.add_polygon(points, get_layer_tuple(layer))
    return c


add_padding_to_size_container = partial(container, function=add_padding_to_size)


@mirrors(
    "gdsfactory.add_padding.get_padding_points",
    type_divergence={
        "component": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference; gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell; gdsfactory10 has no kfactory type (ComponentBase | ComponentReference | kf.kcell.ProtoKCell[float, Any])",
    },
)
def get_padding_points(
    component: Annotated[
        Component | Instance | Any,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference; gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell; gdsfactory10 has no kfactory type (ComponentBase | ComponentReference | kf.kcell.ProtoKCell[float, Any])"
        ),
    ],
    default: float = 50.0,
    top: float | None = None,
    bottom: float | None = None,
    right: float | None = None,
    left: float | None = None,
) -> list[Coordinate]:
    """The padding outline points for a component, as gdsfactory9's.

    Args:
        component: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference; gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell; gdsfactory10 has no kfactory type (ComponentBase | ComponentReference | kf.kcell.ProtoKCell[float, Any])] to add padding.
        default: default padding in um.
        top: north padding in um.
        bottom: south padding in um.
        right: east padding in um.
        left: west padding in um.

    Returns:
        Result of type `list[Coordinate]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_padding import get_padding_points

        c = gf.components.straight(length=10)
        get_padding_points(c, default=2.0)
        ```
    """
    top_val = default if top is None else top
    bottom_val = default if bottom is None else bottom
    right_val = default if right is None else right
    left_val = default if left is None else left

    xmin, xmax = component.xmin, component.xmax
    ymin, ymax = component.ymin, component.ymax
    return [
        (xmin - left_val, ymin - bottom_val),
        (xmax + right_val, ymin - bottom_val),
        (xmax + right_val, ymax + top_val),
        (xmin - left_val, ymax + top_val),
    ]
