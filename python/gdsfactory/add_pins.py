"""gdsfactory10's mirror of gdsfactory9's ``add_pins.py``.

Draws pin marker geometry on ports with the Rust geometry API and registers
logical pins via ``Component.add_pin`` / ``create_pin``.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Annotated, Protocol, overload

import numpy as np

from gdsfactory import _gdsf
from gdsfactory._migration import MirrorRemoved, MirrorTypeDivergence, mirrors

if TYPE_CHECKING:
    from collections.abc import Sequence

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.component import Instance
    from gdsfactory.typings import InstanceOrVInstance, LayerSpec, LayerSpecs, Port


__all__ = [
    "AddInstanceLabelFunction",
    "AddPinFunction",
    "AddPinPathFunction",
    "AddPinsFunction",
    "add_bbox",
    "add_pins",
    "add_pins_container",
    "add_pins_siepic_container",
]

nm = 1e-3
"""One nanometer, in the micron units gdsfactory10 geometry uses."""


def _rotate(
    vector: tuple[float, float], rotation_matrix: np.ndarray
) -> tuple[float, float]:
    """Rotate a vector by a rotation matrix."""
    return rotation_matrix @ vector


@overload
def _layer(component: _gdsf.Component, layer: None) -> None: ...
@overload
def _layer(component: _gdsf.Component, layer: gt.LayerSpec) -> tuple[int, int]: ...


def _layer(
    component: _gdsf.Component, layer: gt.LayerSpec | None
) -> tuple[int, int] | None:
    """A layer as a `(layer, datatype)` pair."""
    if layer is None:
        return None
    from gdsfactory.pdk import get_layer_tuple

    return get_layer_tuple(layer)


def _add_label(
    component: _gdsf.Component,
    text: str,
    position: tuple[float, float],
    layer: gt.LayerSpec,
) -> None:
    component.add_label(tuple(layer), float(position[0]), float(position[1]), str(text))


def _rect_polygon(
    port: _gdsf.Port, length: float, width: float, *, inside: bool = False
) -> list[tuple[float, float]]:
    """Walk the perimeter in the port frame, whose positive x points out."""
    angle = port.orientation * np.pi / 180
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    cx, cy = port.center
    left, right = (-length, 0.0) if inside else (-length / 2, length / 2)
    half = width / 2
    return [
        (cx + ca * x - sa * y, cy + sa * x + ca * y)
        for x, y in ((left, -half), (right, -half), (right, half), (left, half))
    ]


@mirrors("gdsfactory.add_pins.add_bbox")
def add_bbox(
    component: Component,
    bbox_layer: LayerSpec = "DEVREC",
    top: float = 0,
    bottom: float = 0,
    left: float = 0,
    right: float = 0,
) -> Component:
    """Add a bbox outline to a component, as gdsfactory9's.

    Re-modeled: `bbox_layer` is a `(layer, datatype)` pair (no PDK).

    Args:
        component: component to add bbox.
        bbox_layer: bbox layer.
        top: padding.
        bottom: padding.
        left: padding.
        right: padding.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_bbox

        c = gf.Component()
        c << gf.components.straight(length=10)
        add_bbox(c, bbox_layer=(68, 0), top=1, bottom=1)
        c.plot()
        ```
    """
    layer = _layer(component, bbox_layer)
    (dxmin, dymin), (dxmax, dymax) = component.bbox
    points = [
        (dxmin - left, dymin - bottom),
        (dxmax + right, dymin - bottom),
        (dxmax + right, dymax + top),
        (dxmin - left, dymax + top),
    ]
    component.add_polygon(points, layer)
    return component


def get_pin_triangle_polygon_tip(
    port: _gdsf.Port,
) -> tuple[np.ndarray, tuple[float, float]]:
    """The triangle polygon and tip for a port, as gdsfactory9's."""
    p = port
    orientation_rad = p.orientation * (np.pi / 180)
    ca = np.cos(orientation_rad)
    sa = np.sin(orientation_rad)
    d = float(p.width) * 0.5
    cx, cy = p.center
    dbotx, dboty = 0.0, -d
    dtopx, dtopy = 0.0, d
    p0x = cx + ca * dbotx - sa * dboty
    p0y = cy + sa * dbotx + ca * dboty
    p1x = cx + ca * dtopx - sa * dtopy
    p1y = cy + sa * dtopx + ca * dtopy
    ptipx = cx + ca * d
    ptipy = cy + sa * d
    polygon = np.array([[p0x, p0y], [p1x, p1y], [ptipx, ptipy]], dtype=np.float64)
    return polygon, (ptipx, ptipy)


@mirrors("gdsfactory.add_pins.add_pin_triangle")
def add_pin_triangle(
    component: Component,
    port: Port,
    layer: LayerSpec = "PORT",
    layer_label: LayerSpec | None = "TEXT",
) -> None:
    """Add a triangle pin pointing out of a port, as gdsfactory9's.

    Args:
        component: to add pin.
        port: Port.
        layer: for the pin marker.
        layer_label: for the label.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_pin_triangle

        c = gf.Component()
        ref = c << gf.components.straight(length=10)
        add_pin_triangle(c, ref.ports["o1"], layer=(1, 10), layer_label=(66, 0))
        c.plot()
        ```
    """
    polygon, ptip = get_pin_triangle_polygon_tip(port=port)
    component.add_polygon(polygon, _layer(component, layer))
    if layer_label:
        _add_label(component, str(port.name), ptip, _layer(component, layer_label))


@mirrors("gdsfactory.add_pins.add_pin_rectangle_inside")
def add_pin_rectangle_inside(
    component: Component,
    port: Port,
    pin_length: float = 0.1,
    layer: LayerSpec = "PORT",
    layer_label: LayerSpec | None = "TEXT",
) -> None:
    """Add a square pin towards the inside of a port, as gdsfactory9's.

    Args:
        component: to add pins.
        port: Port.
        pin_length: length of the pin marker for the port.
        layer: layer to place the pin rectangle on.
        layer_label: layer to place the text label on. _______________ | | | | | | || | || | | | | __ | |_______________|.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_pin_rectangle_inside

        c = gf.Component()
        ref = c << gf.components.straight(length=10)
        add_pin_rectangle_inside(c, ref.ports["o1"], layer=(1, 10), layer_label=(66, 0))
        c.plot()
        ```
    """
    if layer:
        component.add_polygon(
            _rect_polygon(port, pin_length, port.width, inside=True),
            _layer(component, layer),
        )
    if layer_label:
        _add_label(
            component, str(port.name), port.center, _layer(component, layer_label)
        )


@mirrors("gdsfactory.add_pins.add_pin_rectangle")
def add_pin_rectangle(
    component: Component,
    port: Port,
    pin_length: float = 0.1,
    layer: LayerSpec | None = "PORT",
    layer_label: LayerSpec | None = "TEXT",
    port_margin: float = 0.0,
) -> None:
    """Add a half-out rectangle pin to a port, as gdsfactory9's.

    Args:
        component: to add pin.
        port: Port.
        pin_length: length of the pin marker for the port.
        layer: for the pin marker.
        layer_label: for the label.
        port_margin: margin to port edge. _______________ | | | | | | ||| | ||| | | | | __ | |_______________| __.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_pin_rectangle

        c = gf.Component()
        ref = c << gf.components.straight(length=10)
        add_pin_rectangle(c, ref.ports["o1"], layer=(1, 10), layer_label=(66, 0))
        c.plot()
        ```
    """
    if layer:
        width = port.width + port_margin
        component.add_polygon(
            _rect_polygon(port, pin_length, width), _layer(component, layer)
        )
    if layer_label:
        _add_label(
            component, str(port.name), port.center, _layer(component, layer_label)
        )


class AddPinPathFunction(Protocol):
    """Protocol for a pin-drawing function."""

    def __call__(
        self,
        component: gf.Component,
        port: gf.Port,
        pin_length: float = ...,
        layer: gt.LayerSpec = ...,
        layer_label: gt.LayerSpec = ...,
    ) -> None: ...


@mirrors("gdsfactory.add_pins.add_pin_path")
def add_pin_path(
    component: Component,
    port: Port,
    pin_length: float = 2 * nm,
    layer: LayerSpec = "PORT",
    layer_label: LayerSpec | None = None,
) -> None:
    """Add a half-out path pin to a port, as gdsfactory9's (SiEPIC-compatible).

    Args:
        component: to add pin.
        port: Port.
        pin_length: length of the pin marker for the port.
        layer: for the pin marker.
        layer_label: optional layer label. Defaults to layer. _______________ | | | | | | ||| | ||| | | | | __ | |_______________| __.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_pin_path

        c = gf.Component()
        ref = c << gf.components.straight(length=10)
        add_pin_path(c, ref.ports["o1"], layer=(1, 10))
        len(c.paths((1, 10)))
        ```
    """
    layer_label = layer_label or layer
    angle = port.orientation * np.pi / 180
    ca, sa = float(np.cos(angle)), float(np.sin(angle))
    cx, cy = port.center
    x0, y0 = cx - ca * pin_length / 2, cy - sa * pin_length / 2
    x1, y1 = cx + ca * pin_length / 2, cy + sa * pin_length / 2
    half = port.width / 2
    # A pin is a `width`-wide rectangle along the port direction: drawn as a
    # polygon so it shows in `get_polygons` (gdsfactory10's reader keeps a `Path` element
    # as a path, which the polygon reader does not render).
    px, py = -sa * half, ca * half
    component.add_polygon(
        [
            (x0 + px, y0 + py),
            (x1 + px, y1 + py),
            (x1 - px, y1 - py),
            (x0 - px, y0 - py),
        ],
        _layer(component, layer),
    )
    _add_label(component, str(port.name), port.center, _layer(component, layer_label))


def add_outline(
    component: _gdsf.Component,
    reference: _gdsf.Instance | None = None,
    layer: gt.LayerSpec = "DEVREC",
    **kwargs: object,
) -> None:
    """Add the device outline bbox on a layer, as gdsfactory9's."""
    from gdsfactory.add_padding import get_padding_points

    c = reference or component
    points = get_padding_points(component=c, default=0, **kwargs)
    component.add_polygon(points, _layer(component, layer))


def add_pins_siepic(
    component: _gdsf.Component,
    function: Callable[..., None] = add_pin_path,
    port_type: str = "optical",
    layer: gt.LayerSpec = "PORT",
    pin_length: float | Callable[..., float] = 10 * nm,
    **kwargs: object,
) -> _gdsf.Component:
    """Add SiEPIC pins to a component, as gdsfactory9's.

    A port whose `port_type` is set and differs from the requested one is
    skipped; an `unspecified` port gets a pin.
    """
    for port in component.ports:
        if (
            port_type is not None
            and port.port_type != "unspecified"
            and port.port_type != port_type
        ):
            continue
        function(
            component=component, port=port, layer=layer, pin_length=pin_length, **kwargs
        )
    return component


add_pins_siepic_optical = add_pins_siepic
"""The optical SiEPIC pins, as gdsfactory's."""

add_pins_siepic_electrical = partial(
    add_pins_siepic, port_type="electrical", layer="PORTE"
)
"""The electrical SiEPIC pins, as gdsfactory's."""


class AddPinFunction(Protocol):
    """Protocol for a per-port pin function."""

    def __call__(
        self, component: gf.Component, port: gf.Port, **kwargs: object
    ) -> None: ...


def add_pins(
    component: _gdsf.Component,
    port_type: str | None = None,
    function: Callable[..., None] = add_pin_rectangle_inside,
    skip_cross_sections: Sequence[str] | None = None,
    **kwargs: object,
) -> None:
    """Add pin markers to a component's ports, as gdsfactory9's.

    A `port_type` pins only the ports of that `port_type` (a legacy type, else
    the domain); an `unspecified` port counts as `optical`, as
    gdsfactory9's default port type. `skip_cross_sections` skips by
    cross-section name.
    """
    ports = list(component.ports)
    if port_type is not None:
        accepted = {port_type, "unspecified"} if port_type == "optical" else {port_type}
        ports = [port for port in ports if port.port_type in accepted]
    if skip_cross_sections:
        ports = [
            port for port in ports if port.cross_section_name not in skip_cross_sections
        ]
    for port in ports:
        function(component, port, **kwargs)


add_pins_triangle = partial(add_pins, function=add_pin_triangle)
"""`add_pins` with triangle pins, as gdsfactory's."""

add_pins_center = partial(add_pins, function=add_pin_rectangle)
"""`add_pins` with centre rectangle pins, as gdsfactory's."""

add_pin_inside1nm = partial(
    add_pin_rectangle_inside, pin_length=1 * nm, layer_label=None
)
"""A 1 nm inside pin, as gdsfactory's."""

add_pin_inside2um = partial(add_pin_rectangle_inside, pin_length=2, layer_label=None)
"""A 2 um inside pin, as gdsfactory's."""

add_pins_inside1nm = partial(add_pins, function=add_pin_inside1nm)
"""`add_pins` with 1 nm inside pins, as gdsfactory's."""

add_pins_inside2um = partial(add_pins, function=add_pin_inside2um)
"""`add_pins` with 2 um inside pins, as gdsfactory's."""


@mirrors(
    "gdsfactory.add_pins.add_settings_label",
    type_divergence={
        "reference": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
    },
)
def add_settings_label(
    component: Component,
    reference: Annotated[
        Instance | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ] = None,
    layer_label: LayerSpec = "LABEL_SETTINGS",
    with_yaml_format: bool = False,
) -> None:
    """Add the component's (or `reference`'s cell's) info as a label, as gdsfactory9's.

    The text is ``settings=<json>``, or a YAML dump with `with_yaml_format`,
    placed at the reference's (or component's) center.

    Args:
        component: to add pins.
        reference: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] ComponentReference.
        layer_label: layer spec.
        with_yaml_format: add yaml format, False uses json.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_settings_label

        c = gf.Component()
        c << gf.components.straight(length=10)
        add_settings_label(c, layer_label=(202, 0))
        len(c.labels())
        ```
    """
    import json

    import yaml

    reference_or_component = reference or component
    info = (
        reference_or_component.cell.info
        if hasattr(reference_or_component, "cell")
        else reference_or_component.info
    )
    settings_dict = dict(info.items())
    text = (
        yaml.safe_dump(settings_dict)
        if with_yaml_format
        else f"settings={json.dumps(settings_dict)}"
    )
    if len(text) > 1024:
        raise ValueError(f"label > 1024 characters: {text}")
    center = reference_or_component.center
    _add_label(component, text, center, _layer(component, layer_label))


class AddInstanceLabelFunction(Protocol):
    """Protocol for a per-instance label function."""

    def __call__(
        self, component: gf.Component, reference: gf.Instance | None = None
    ) -> None: ...


class AddPinsFunction(Protocol):
    """Protocol for a per-instance pin function."""

    def __call__(
        self, component: gf.Component, reference: gf.Instance | None = None
    ) -> None: ...


@mirrors(
    "gdsfactory.add_pins.add_pins_and_outline",
    type_divergence={
        "reference": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
    },
)
def add_pins_and_outline(
    component: Component,
    reference: Annotated[
        Instance | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ] = None,
    add_outline_function: AddInstanceLabelFunction | None = add_outline,
    add_pins_function: AddPinsFunction | None = add_pins,
    add_settings_function: AddInstanceLabelFunction | None = add_settings_label,
    add_instance_label_function: AddInstanceLabelFunction | None = add_settings_label,
) -> None:
    """Add pins and the component outline, as gdsfactory9's.

    Args:
        component: where to add the markers.
        reference: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] to add pins.
        add_outline_function: to add outline around the component.
        add_pins_function: to add pins to ports.
        add_settings_function: to add outline around the component.
        add_instance_label_function: labels each instance.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_pins_and_outline

        c = gf.Component()
        ref = c << gf.components.straight(length=10)
        c.add_ports(ref.ports)
        add_pins_and_outline(c)
        c.plot()
        ```
    """
    if add_outline_function:
        add_outline_function(component=component, reference=reference)
    if add_pins_function:
        add_pins_function(component, reference)
    if add_settings_function:
        add_settings_function(component=component, reference=reference)
    if add_instance_label_function:
        add_instance_label_function(component=component, reference=reference)


from gdsfactory.component import container

add_pins_container = partial(container, function=add_pins)
"""`add_pins` in a container, as gdsfactory's."""

add_pins_siepic_container = partial(container, function=add_pins_siepic)
"""`add_pins_siepic` in a container, as gdsfactory's."""


@mirrors("gdsfactory.add_pins.add_bbox_siepic")
def add_bbox_siepic(
    component: Component,
    bbox_layer: LayerSpec = "DEVREC",
    remove_layers: LayerSpecs = ("PORT", "PORTE"),
) -> Component:
    """A copy of `component` without the port layers, plus a bbox, as gdsfactory9's.

    Re-modeled: gdsfactory10 has no `remove_layers`, so a new component is built from
    the kept polygons and the bbox.

    Args:
        component: to add bbox.
        bbox_layer: bounding box.
        remove_layers: remove other layers.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_bbox_siepic

        c = gf.components.straight(length=10)
        add_bbox_siepic(c, bbox_layer=(68, 0)).plot()
        ```
    """
    from gdsfactory._gdsf import Component
    from gdsfactory.pdk import get_layer_tuple

    bbox = tuple(get_layer_tuple(bbox_layer))
    remove = {tuple(get_layer_tuple(layer)) for layer in (remove_layers or ())}
    remove.add(bbox)
    c = Component()
    for layer in component.layers():
        layer = tuple(layer)
        if layer in remove:
            continue
        for polygon in component.polygons(layer):
            c.add_polygon(polygon, layer)
    (xmin, ymin), (xmax, ymax) = component.bbox
    c.add_polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)], bbox)
    c.add_ports(component.ports)
    return c


@mirrors(
    "gdsfactory.add_pins.add_electrical_pins",
    removed={
        "pin_type": "gdsfactory10's stored pin record is (name, ports) and no gdsfactory10 consumer reads a DC/RF tag; persisting it would add a store field for nothing to read"
    },
)
def add_electrical_pins(
    component: Component,
    port_pin_mapping: dict[str, list[str]] | None = None,
    pin_layer_map: dict[LayerSpec, LayerSpec] | None = None,
    pin_label_layer_map: dict[LayerSpec, LayerSpec] | None = None,
    default_pin_layer: LayerSpec | None = None,
    default_label_layer: LayerSpec | None = None,
    pin_function: AddPinFunction = add_pin_rectangle_inside,
    pin_type: Annotated[
        str,
        MirrorRemoved(
            "gdsfactory10's stored pin record is (name, ports) and no gdsfactory10 consumer reads a DC/RF tag; persisting it would add a store field for nothing to read"
        ),
    ] = "DC",
) -> None:
    """Draw pin markers and record logical pins for electrical ports, as gdsfactory9's.

    Only a port whose `port_type` is `electrical` gets a pin;
    `component.add_pin` records each logical pin as (name, ports). A
    given `pin_layer_map` (or `pin_label_layer_map`) replaces the default
    layer: a port whose layer it does not list gets no marker on that layer.

    Args:
        component: Component to add pins to.
        port_pin_mapping: Explicit mapping from pin name to port names. When provided, each key becomes a logical pin whose ports are looked up by name from the component. When None, electrical ports are auto-grouped by their own name.
        pin_layer_map: Mapping from port layer to pin layer for PDK-specific layer routing. When None, ``default_pin_layer`` is used as fallback (which itself defaults to None, meaning no pin markers are drawn).
        pin_label_layer_map: Mapping from port layer to label layer for PDK-specific label routing. When None, ``default_label_layer`` is used as fallback.
        default_pin_layer: Fallback pin layer used when ``pin_layer_map`` is not provided.
        default_label_layer: Fallback label layer used when ``pin_label_layer_map`` is not provided.
        pin_function: Function to draw each pin marker.
        pin_type: [removed: gdsfactory10's stored pin record is (name, ports) and no gdsfactory10 consumer reads a DC/RF tag; persisting it would add a store field for nothing to read] Pin type string passed to create_pin().

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_electrical_pins

        c = gf.Component()
        ref = c << gf.components.pad()
        c.add_ports(ref.ports)
        add_electrical_pins(c)
        len(c.pins)
        ```
    """
    if port_pin_mapping is not None:
        by_name = {
            pin_name: [component.ports[port_name] for port_name in port_names]
            for pin_name, port_names in port_pin_mapping.items()
        }
    else:
        # Only electrical ports get a pin, as gdsfactory's (a port's domain).
        by_name = {
            port.name: [port]
            for port in component.ports
            if port.port_type == "electrical"
        }

    for _name, ports in by_name.items():
        for port in ports:
            pin_layer = (
                pin_layer_map.get(port.layer) if pin_layer_map else default_pin_layer
            )
            label_layer = (
                pin_label_layer_map.get(port.layer)
                if pin_label_layer_map
                else default_label_layer
            )
            if pin_layer or label_layer:
                pin_function(component, port, layer=pin_layer, layer_label=label_layer)
        component.add_pin(_name, [port.name for port in ports])


def _instance_label_layer() -> tuple[int, int]:
    """The layer an instance label goes on: the PDK's `LABEL_INSTANCE`, else
    `(1, 0)`, as gdsfactory9's `add_instance_label` falls back."""
    try:
        from gdsfactory.pdk import get_layer_tuple

        return tuple(get_layer_tuple("LABEL_INSTANCE"))
    except Exception:
        return (1, 0)


@mirrors("gdsfactory.add_pins.add_instance_label")
def add_instance_label(
    component: Component,
    reference: InstanceOrVInstance,
    layer: LayerSpec | None = None,
    instance_name: str | None = None,
) -> None:
    """Add a label at a reference in a component, as gdsfactory9's.

    Re-modeled: the fallback instance name uses the reference's own name (gdsfactory10
    references expose no child cell name).

    Args:
        component: to add instance label.
        reference: to add label.
        layer: layer for the label.
        instance_name: label name.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_instance_label

        c = gf.Component()
        ref = c << gf.components.straight(length=10)
        add_instance_label(c, ref, layer=(66, 0))
        len(c.labels())
        ```
    """
    if layer is None:
        layer = _instance_label_layer()
    instance_name = (
        instance_name or f"{reference.name},{int(reference.x)},{int(reference.y)}"
    )
    _add_label(component, instance_name, reference.center, layer)
