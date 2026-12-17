"""gdsfactory10's mirror of gdsfactory9's ``add_ports.py``.

gdsfactory10 reads marker geometry through its Rust geometry API. The marker readers
(`add_ports_from_markers_*`, `add_ports_from_boxes`) are gdsfactory 9.51's
algorithm: boundary-flush and aspect-ratio orientation, `inside` edge
placement, 2 nm width snapping, clockwise registration and renaming.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from gdsfactory import _gdsf
from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from typing import Sequence

    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import AngleInDegrees, LayerSpec


__all__ = [
    "add_ports_from_boxes",
    "add_ports_from_labels",
    "add_ports_from_markers_center",
    "add_ports_from_markers_inside",
    "add_ports_from_markers_square",
    "add_ports_from_siepic_pins",
]


_SNAP_WIDTH = 0.002
"""gdsfactory 9.51 snaps every marker port's width to 2 nm."""


def _should_skip_marker(
    dx: float,
    dy: float,
    min_pin_area_um2: float | None,
    max_pin_area_um2: float | None,
    skip_square_ports: bool,
    debug: bool = False,
) -> bool:
    """True when a marker is filtered out by area or shape, as gdsfactory9's."""
    from gdsfactory.snap import snap_to_grid

    area = dx * dy
    if min_pin_area_um2 and area < min_pin_area_um2:
        if debug:
            print(f"skipping port at ({dx}, {dy}) with min_pin_area_um2 {area}")
        return True
    if max_pin_area_um2 and area > max_pin_area_um2:
        return True
    if skip_square_ports and snap_to_grid(dx) == snap_to_grid(dy):
        if debug:
            print(f"skipping square port at ({dx}, {dy})")
        return True
    return False


def _infer_port_direction(
    x: float,
    y: float,
    dx: float,
    dy: float,
    pxmin: float,
    pymin: float,
    pxmax: float,
    pymax: float,
    xc: float,
    yc: float,
    dxmin: float,
    dymin: float,
    dxmax: float,
    dymax: float,
    tol: float,
    ports_on_short_side: bool = False,
) -> tuple[float, float, float, float]:
    """`(orientation, width, x, y)` of a marker, as gdsfactory9's.

    A marker flush (within `tol`) with exactly one component boundary faces
    out of it. Otherwise a rectangle faces east/west or north/south by its
    aspect (`ports_on_short_side` swaps the sides), on the side of
    `(xc, yc)` it sits; a square takes the first flush boundary (east, west,
    north, south), else east/west by its right edge.
    """
    boundaries = [
        (0.0, dy, dxmax - pxmax),
        (180.0, dy, pxmin - dxmin),
        (90.0, dx, dymax - pymax),
        (270.0, dx, pymin - dymin),
    ]
    flush = [b for b in boundaries if abs(b[2]) < tol]
    if len(flush) == 1:
        orientation, width, _ = flush[0]
        return orientation, width, x, y

    is_horizontal = (dy < dx) if ports_on_short_side else (dx < dy)
    is_vertical = (dy > dx) if ports_on_short_side else (dx > dy)
    if is_horizontal:
        return (0.0 if x > xc else 180.0), dy, x, y
    if is_vertical:
        return (90.0 if y > yc else 270.0), dx, x, y
    for orientation, width, distance in boundaries:
        if abs(distance) < tol:
            return orientation, width, x, y
    return (0.0 if pxmax > xc else 180.0), dy, x, y


def _apply_inside_position(
    orientation: float,
    x: float,
    y: float,
    pxmin: float,
    pymin: float,
    pxmax: float,
    pymax: float,
    inside: bool,
    use_opposite_side: bool = False,
) -> tuple[float, float]:
    """The port position: the marker centre, or with `inside` its outer edge
    (the inner edge with `use_opposite_side`), as gdsfactory9's."""
    if not inside:
        return x, y
    port_mapping = {
        0.0: (True, pxmax, pxmin),
        180.0: (True, pxmin, pxmax),
        90.0: (False, pymax, pymin),
        270.0: (False, pymin, pymax),
    }
    if orientation not in port_mapping:
        return x, y
    modifies_x, default_val, opp_val = port_mapping[orientation]
    new_val = opp_val if use_opposite_side else default_val
    return (new_val, y) if modifies_x else (x, new_val)


def _snap_port_width(width: float, pin_extra_width: float) -> float:
    """`width - pin_extra_width` snapped to 2 nm, as gdsfactory9's."""
    return float(np.round((width - pin_extra_width) / _SNAP_WIDTH) * _SNAP_WIDTH)


def _segment_touches_box(
    a: tuple[float, float],
    b: tuple[float, float],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> bool:
    """True when segment `a`-`b` meets the closed box `[x0, x1] x [y0, y1]`."""
    (ax, ay), (bx, by) = a, b
    if max(ax, bx) < x0 or min(ax, bx) > x1 or max(ay, by) < y0 or min(ay, by) > y1:
        return False
    sides = {
        np.sign((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
        for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    }
    return not (sides == {1.0} or sides == {-1.0})


def _inside_polygon(
    px: float, py: float, points: Sequence[tuple[float, float]]
) -> bool:
    """True when `(px, py)` is strictly inside the polygon (ray casting)."""
    inside = False
    n = len(points)
    for i in range(n):
        (ax, ay), (bx, by) = points[i], points[(i + 1) % n]
        if (ay > py) != (by > py) and px < ax + (py - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def _edges(
    points: Sequence[tuple[float, float]],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    return [(points[i], points[(i + 1) % len(points)]) for i in range(len(points))]


def _layer_order(layers: Sequence[gt.LayerSpec]) -> list[gt.LayerSpec]:
    """`layers` in the active PDK's layer order, then the rest by number,
    standing in for gdsfactory9's layer indices."""
    from gdsfactory.pdk import get_active_pdk, get_layer_tuple

    rank = {}
    try:
        for position, layer in enumerate(get_active_pdk()._layer_map()):
            rank.setdefault(get_layer_tuple(layer), position)
    except Exception:  # a PDK without an iterable layer map
        rank = {}
    return sorted(layers, key=lambda layer: (rank.get(layer, len(rank)), layer))


def _auto_detect_port_layer(
    component: _gdsf.Component,
    x: float,
    y: float,
    width: float,
    dbu: float,
    default_layer: gt.LayerSpec,
    pin_layer: gt.LayerSpec,
) -> gt.LayerSpec:
    """The port layer found at `(x, y)`, as gdsfactory9's.

    `default_layer` when one of its (merged) polygon edges passes within 1 nm
    of `(x, y)`. Otherwise, of the other layers (not `pin_layer`) with an edge
    there whose length matches `width` (within 0.1 µm), the one whose polygon
    at `(x, y)` is smallest; `default_layer` when none matches.
    """
    tol = 0.001
    box = (x - tol, y - tol, x + tol, y + tol)
    polygons = component.get_polygons(merge=True, by="tuple")

    def touching_edges(
        layer: gt.LayerSpec,
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        return [
            edge
            for polygon in polygons.get(layer, [])
            for edge in _edges([tuple(map(float, p)) for p in polygon])
            if _segment_touches_box(*edge, *box)
        ]

    if touching_edges(default_layer):
        return default_layer

    best, best_area = None, float("inf")
    for layer in _layer_order(list(polygons)):
        if layer in (default_layer, pin_layer):
            continue
        edges = touching_edges(layer)
        if not edges:
            continue
        if not any(
            np.isclose(float(np.hypot(b[0] - a[0], b[1] - a[1])), width, atol=0.1)
            for a, b in edges
        ):
            continue
        for polygon in polygons[layer]:
            points = [tuple(map(float, p)) for p in polygon]
            if not (
                any(_segment_touches_box(*edge, *box) for edge in _edges(points))
                or _inside_polygon(x, y, points)
            ):
                continue
            xs, ys = zip(*points)
            area = abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1))) / 2
            if area < best_area:
                best_area, best = area, layer
            break
    return best if best is not None else default_layer


class _MarkerPort:
    """A port about to be added: what `sort_ports_clockwise` reads."""

    __slots__ = ("name", "x", "y", "width", "orientation", "layer", "port_type")

    def __init__(
        self,
        name: str,
        x: float,
        y: float,
        width: float,
        orientation: float,
        layer: gt.LayerSpec,
        port_type: str,
    ) -> None:
        self.name = name
        self.x = x
        self.y = y
        self.width = width
        self.orientation = orientation
        self.layer = layer
        self.port_type = port_type


def _same_port(port: _gdsf.Port, candidate: _gdsf.Port, dbu: float) -> bool:
    """True when an existing port sits where the candidate would, facing the
    same way: gdsfactory 9.51 refuses those whatever their width, layer or
    type."""
    x, y = port.center
    return (
        round(x / dbu) == round(candidate.x / dbu)
        and round(y / dbu) == round(candidate.y / dbu)
        and port.orientation % 360 == candidate.orientation % 360
    )


def _rename_ports_in_place(component: _gdsf.Component) -> None:
    """gdsfactory9's `component.auto_rename_ports()`: every port renamed as
    `gf.port.auto_rename_ports` names them, on `component` itself."""
    from gdsfactory import port as _port

    renames = {}
    for selector, prefix in (
        (_port._select_ports_optical_or_unspecified, "o"),
        (_port.select_ports_electrical, "e"),
        (_port.select_ports_placement, "p"),
    ):
        renames.update(
            _port._selected_renames(
                component, selector, _port._rename_ports_clockwise, prefix
            )
        )
    ports = list(component.ports)
    component.clear_ports()
    for port in ports:
        component.add_port(renames.get(port.name, port.name), port=port)


def _register_ports(
    component: _gdsf.Component,
    ports: list[_gdsf.Port],
    auto_rename_ports: bool,
    allow_none_names: bool = False,
) -> _gdsf.Component:
    """Add `ports` clockwise, refusing a name or port already there, then
    rename every port with `auto_rename_ports`, as gdsfactory9's."""
    from gdsfactory.port import sort_ports_clockwise

    dbu = float(component.kcl.dbu)
    for port in sort_ports_clockwise(ports):
        if allow_none_names and port.name is None:
            continue
        existing = list(component.ports)
        if (port.name is not None and port.name in [p.name for p in existing]) or any(
            _same_port(p, port, dbu) for p in existing
        ):
            component_ports = [p.name for p in existing]
            raise ValueError(
                f"port {port.name!r} already in {component_ports}. "
                "You can pass a port_name_prefix to add it with a different name."
            )
        component.add_port(
            port.name,
            center=(port.x, port.y),
            width=port.width,
            orientation=port.orientation,
            layer=port.layer,
            port_type=port.port_type,
        )
    if auto_rename_ports:
        _rename_ports_in_place(component)
    return component


def _is_box(points: Sequence[tuple[float, float]]) -> bool:
    """True when `points` is an axis-aligned rectangle (gdsfactory9's box shape)."""
    points = list(points)
    if len(points) > 1 and points[0] == points[-1]:
        points = points[:-1]
    if len(points) != 4:
        return False
    xs = {round(x, 9) for x, _ in points}
    ys = {round(y, 9) for _, y in points}
    if len(xs) != 2 or len(ys) != 2:
        return False
    return all(
        (round(a[0], 9) == round(b[0], 9)) != (round(a[1], 9) == round(b[1], 9))
        for a, b in _edges(points)
    )


def _markers_center(
    component: _gdsf.Component,
    pin_layer: gt.LayerSpec,
    port_layer: gt.LayerSpec | None,
    inside: bool,
    tol: float,
    pin_extra_width: float,
    min_pin_area_um2: float | None,
    max_pin_area_um2: float | None,
    skip_square_ports: bool,
    xcenter: float | None,
    ycenter: float | None,
    port_name_prefix: str | None,
    port_type: str,
    ports_on_short_side: bool,
    auto_rename_ports: bool,
    auto_detect_port_layer: bool,
    debug: bool,
) -> _gdsf.Component:
    """gdsfactory 9.51's `add_ports_from_markers_center` body."""
    from gdsfactory.pdk import get_layer_tuple

    xc = xcenter or component.x
    yc = ycenter or component.y
    dxmax = component.xmax
    dxmin = component.xmin
    dymax = component.ymax
    dymin = component.ymin
    dbu = float(component.kcl.dbu)

    layer = get_layer_tuple(port_layer or pin_layer)
    port_locations = []
    port_name_prefix = port_name_prefix or ("o" if port_type == "optical" else "e")
    pin = get_layer_tuple(pin_layer)

    # The flattened markers, as gdsfactory's `get_polygons` reads the hierarchy.
    port_markers = component.get_polygons(by="tuple", layers=[pin]).get(pin, [])
    if not len(port_markers):
        warnings.warn(f"no pin layer {pin} found in {component.layers}", stacklevel=4)
        return component

    ports = []
    for i, p in enumerate(port_markers):
        port_name = f"{port_name_prefix}{i + 1}" if port_name_prefix else str(i)
        # gdsfactory reads the marker's box in database units, then scales.
        xs = [round(float(point[0]) / dbu) for point in p]
        ys = [round(float(point[1]) / dbu) for point in p]
        pxmin, pymin, pxmax, pymax = (
            float(min(xs)),
            float(min(ys)),
            float(max(xs)),
            float(max(ys)),
        )
        x = (pxmax + pxmin) / 2
        y = (pymin + pymax) / 2
        dy = abs(pymax - pymin)
        dx = abs(pxmax - pxmin)
        dx *= dbu
        dy *= dbu
        x *= dbu
        y *= dbu
        pxmax *= dbu
        pymax *= dbu
        pxmin *= dbu
        pymin *= dbu

        if _should_skip_marker(
            dx, dy, min_pin_area_um2, max_pin_area_um2, skip_square_ports, debug
        ):
            continue

        orientation, width, x, y = _infer_port_direction(
            x,
            y,
            dx,
            dy,
            pxmin,
            pymin,
            pxmax,
            pymax,
            xc,
            yc,
            dxmin,
            dymin,
            dxmax,
            dymax,
            tol,
            ports_on_short_side,
        )
        x, y = _apply_inside_position(
            orientation, x, y, pxmin, pymin, pxmax, pymax, inside
        )
        # gdsfactory 9.51 subtracts pin_extra_width twice here.
        width = _snap_port_width(width - pin_extra_width, pin_extra_width)

        port_layer_tuple = layer
        if auto_detect_port_layer:
            port_layer_tuple = _auto_detect_port_layer(
                component, x, y, width, dbu, layer, pin
            )

        if (x, y) not in port_locations:
            port_locations.append((x, y))
            ports.append(
                _MarkerPort(
                    port_name, x, y, width, orientation, port_layer_tuple, port_type
                )
            )

    return _register_ports(component, ports, auto_rename_ports)


@mirrors("gdsfactory.add_ports.add_ports_from_boxes")
def add_ports_from_boxes(
    component: Component,
    pin_layer: LayerSpec,
    port_layer: LayerSpec | None = None,
    inside: bool = False,
    use_opposite_side: bool = False,
    tol: float = 0.1,
    pin_extra_width: float = 0.0,
    min_pin_area_um2: float | None = None,
    max_pin_area_um2: float | None = 150.0 * 150.0,
    skip_square_ports: bool = False,
    xcenter: float | None = None,
    ycenter: float | None = None,
    port_name_prefix: str | None = None,
    port_type: str = "optical",
    ports_on_short_side: bool = False,
    auto_rename_ports: bool = True,
    debug: bool = False,
) -> Component:
    """Add a port per marker box, as gdsfactory9's.

    gdsfactory9 reads the box shapes on `pin_layer`; gdsfactory10 has no separate box
    shape, so a box is any axis-aligned rectangle on `pin_layer` (in the
    flattened hierarchy). A rectangle gdsfactory9 stores as a polygon is a box
    here too.

    Args:
        component: to read polygons from and to write ports to.
        pin_layer: layer for pin maker.
        port_layer: for the new created port. Defaults to pin_layer.
        inside: True-> markers inside. False-> markers at center.
        use_opposite_side: if True and inside=True, place port at opposite edge of pin.
        tol: tolerance area to search ports at component boundaries dxmin, dymin, dxmax, dxmax.
        pin_extra_width: 2*offset from pin to straight.
        min_pin_area_um2: ignores pins with area smaller than min_pin_area_um2.
        max_pin_area_um2: ignore pins for area above certain size.
        skip_square_ports: skips square ports (hard to guess orientation).
        xcenter: for guessing orientation of rectangular ports.
        ycenter: for guessing orientation of rectangular ports.
        port_name_prefix: defaults to 'o' for optical and 'e' for electrical ports.
        port_type: type of port (optical, electrical ...).
        ports_on_short_side: if the port is on the short side rather than the long side.
        auto_rename_ports: if True auto rename ports to avoid duplicates.
        debug: if True prints ports that are skipped.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_ports import add_ports_from_boxes

        c = gf.Component()
        c.add_polygon([(0, -0.25), (10, -0.25), (10, 0.25), (0, 0.25)], layer=(1, 0))
        c.add_polygon([(0, -0.25), (0.2, -0.25), (0.2, 0.25), (0, 0.25)], layer=(1, 10))
        add_ports_from_boxes(c, pin_layer=(1, 10), port_layer=(1, 0))
        [p.name for p in c.ports]
        ```
    """
    from gdsfactory.pdk import get_layer_tuple

    xc = xcenter or component.x
    yc = ycenter or component.y
    dxmax = component.xmax
    dxmin = component.xmin
    dymax = component.ymax
    dymin = component.ymin

    port_locations = []
    ports = []
    port_name_prefix = port_name_prefix or ("o" if port_type == "optical" else "e")

    pin = get_layer_tuple(pin_layer)
    layer = get_layer_tuple(port_layer or pin_layer)

    port_markers = [
        points
        for points in (
            [(float(x), float(y)) for x, y in polygon]
            for polygon in component.get_polygons(by="tuple", layers=[pin]).get(pin, [])
        )
        if _is_box(points)
    ]
    for i, p in enumerate(port_markers):
        port_name = f"{port_name_prefix}{i + 1}" if port_name_prefix else str(i)
        xs, ys = zip(*p)
        pxmin, pymin, pxmax, pymax = min(xs), min(ys), max(xs), max(ys)

        x = (pxmax + pxmin) / 2
        y = (pymin + pymax) / 2
        dy = abs(pymax - pymin)
        dx = abs(pxmax - pxmin)

        if _should_skip_marker(
            dx, dy, min_pin_area_um2, max_pin_area_um2, skip_square_ports, debug
        ):
            continue

        orientation, width, x, y = _infer_port_direction(
            x,
            y,
            dx,
            dy,
            pxmin,
            pymin,
            pxmax,
            pymax,
            xc,
            yc,
            dxmin,
            dymin,
            dxmax,
            dymax,
            tol,
            ports_on_short_side,
        )
        x, y = _apply_inside_position(
            orientation, x, y, pxmin, pymin, pxmax, pymax, inside, use_opposite_side
        )
        width = _snap_port_width(width, pin_extra_width)

        if (x, y) not in port_locations:
            port_locations.append((x, y))
            ports.append(
                _MarkerPort(port_name, x, y, width, orientation, layer, port_type)
            )

    return _register_ports(component, ports, auto_rename_ports, allow_none_names=True)


@mirrors("gdsfactory.add_ports.add_ports_from_markers_center")
def add_ports_from_markers_center(
    component: Component,
    pin_layer: LayerSpec,
    port_layer: LayerSpec | None = None,
    inside: bool = False,
    tol: float = 0.1,
    pin_extra_width: float = 0.0,
    min_pin_area_um2: float | None = None,
    max_pin_area_um2: float | None = None,
    skip_square_ports: bool = False,
    xcenter: float | None = None,
    ycenter: float | None = None,
    port_name_prefix: str | None = None,
    port_type: str = "optical",
    ports_on_short_side: bool = False,
    auto_rename_ports: bool = True,
    auto_detect_port_layer: bool = False,
    debug: bool = False,
) -> Component:
    """Add a port at each marker's center, as gdsfactory9's.

    Each marker on `pin_layer` (in the flattened hierarchy) becomes a port at
    its centre, or with `inside` at its outer edge. A marker flush (within
    `tol`) with one component boundary faces out of it; otherwise a rectangle
    faces out of its long side (its short side with `ports_on_short_side`)
    toward the side of `(xcenter, ycenter)` it sits on (the component centre by
    default), and a square takes the first flush boundary or else east/west.
    The width is the marker's side less `pin_extra_width` twice, snapped to
    2 nm, as gdsfactory 9.51's.

    Args:
        component: to read polygons from and to write ports to.
        pin_layer: layer for pin maker.
        port_layer: for the new created port. Defaults to pin_layer.
        inside: True-> markers inside. False-> markers at center.
        tol: tolerance area to search ports at component boundaries dxmin, dymin, dxmax, dxmax.
        pin_extra_width: 2*offset from pin to straight.
        min_pin_area_um2: ignores pins with area smaller than min_pin_area_um2.
        max_pin_area_um2: ignore pins for area above certain size.
        skip_square_ports: skips square ports (hard to guess orientation).
        xcenter: for guessing orientation of rectangular ports.
        ycenter: for guessing orientation of rectangular ports.
        port_name_prefix: defaults to 'o' for optical and 'e' for electrical ports.
        port_type: type of port (optical, electrical ...).
        ports_on_short_side: if the port is on the short side rather than the long side.
        auto_rename_ports: if True auto rename ports to avoid duplicates.
        auto_detect_port_layer: if True, detect the actual port layer from adjacent component geometry when port_layer has no geometry at the port position.
        debug: if True prints ports that are skipped.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_ports import add_ports_from_markers_center

        c = gf.Component()
        c.add_polygon([(0, -0.25), (10, -0.25), (10, 0.25), (0, 0.25)], layer=(1, 0))
        c.add_polygon([(0, -0.25), (0.2, -0.25), (0.2, 0.25), (0, 0.25)], layer=(1, 10))
        add_ports_from_markers_center(c, pin_layer=(1, 10), port_layer=(1, 0))
        [p.name for p in c.ports]
        ```
    """
    return _markers_center(
        component,
        pin_layer,
        port_layer,
        inside,
        tol,
        pin_extra_width,
        min_pin_area_um2,
        max_pin_area_um2,
        skip_square_ports,
        xcenter,
        ycenter,
        port_name_prefix,
        port_type,
        ports_on_short_side,
        auto_rename_ports,
        auto_detect_port_layer,
        debug,
    )


@mirrors("gdsfactory.add_ports.add_ports_from_markers_inside")
def add_ports_from_markers_inside(
    component: Component,
    pin_layer: LayerSpec,
    port_layer: LayerSpec | None = None,
    inside: bool = True,
    tol: float = 0.1,
    pin_extra_width: float = 0.0,
    min_pin_area_um2: float | None = None,
    max_pin_area_um2: float | None = None,
    skip_square_ports: bool = False,
    xcenter: float | None = None,
    ycenter: float | None = None,
    port_name_prefix: str | None = None,
    port_type: str = "optical",
    ports_on_short_side: bool = False,
    auto_rename_ports: bool = True,
    auto_detect_port_layer: bool = False,
    debug: bool = False,
) -> Component:
    """Add a port inside each marker, as gdsfactory9's.

    gdsfactory9's `partial(add_ports_from_markers_center, inside=True)`: the
    port sits on the marker's outer edge.

    Args:
        component: to read polygons from and to write ports to.
        pin_layer: layer for pin maker.
        port_layer: for the new created port. Defaults to pin_layer.
        inside: True-> markers inside. False-> markers at center.
        tol: tolerance area to search ports at component boundaries dxmin, dymin, dxmax, dxmax.
        pin_extra_width: 2*offset from pin to straight.
        min_pin_area_um2: ignores pins with area smaller than min_pin_area_um2.
        max_pin_area_um2: ignore pins for area above certain size.
        skip_square_ports: skips square ports (hard to guess orientation).
        xcenter: for guessing orientation of rectangular ports.
        ycenter: for guessing orientation of rectangular ports.
        port_name_prefix: defaults to 'o' for optical and 'e' for electrical ports.
        port_type: type of port (optical, electrical ...).
        ports_on_short_side: if the port is on the short side rather than the long side.
        auto_rename_ports: if True auto rename ports to avoid duplicates.
        auto_detect_port_layer: if True, detect the actual port layer from adjacent component geometry when port_layer has no geometry at the port position.
        debug: if True prints ports that are skipped.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_ports import add_ports_from_markers_inside

        c = gf.Component()
        c.add_polygon([(0, -0.25), (10, -0.25), (10, 0.25), (0, 0.25)], layer=(1, 0))
        c.add_polygon([(0, -0.25), (0.2, -0.25), (0.2, 0.25), (0, 0.25)], layer=(1, 10))
        add_ports_from_markers_inside(c, pin_layer=(1, 10), port_layer=(1, 0))
        [p.name for p in c.ports]
        ```
    """
    return _markers_center(
        component,
        pin_layer,
        port_layer,
        inside,
        tol,
        pin_extra_width,
        min_pin_area_um2,
        max_pin_area_um2,
        skip_square_ports,
        xcenter,
        ycenter,
        port_name_prefix,
        port_type,
        ports_on_short_side,
        auto_rename_ports,
        auto_detect_port_layer,
        debug,
    )


@mirrors("gdsfactory.add_ports.add_ports_from_markers_square")
def add_ports_from_markers_square(
    component: Component,
    pin_layer: LayerSpec = "DEVREC",
    port_layer: LayerSpec | None = None,
    orientation: AngleInDegrees = 90,
    min_pin_area_um2: float = 0,
    max_pin_area_um2: float | None = 150 * 150,
    pin_extra_width: float = 0.0,
    port_names: Sequence[str] | None = None,
    port_name_prefix: str | None = None,
    port_type: str = "optical",
) -> Component:
    """Add a port at each square marker, as gdsfactory9's.

    Each square marker on `pin_layer` (in the flattened hierarchy) whose area
    lies strictly between `min_pin_area_um2` and `max_pin_area_um2` becomes a
    port at its centre facing `orientation`, named from `port_names` (else
    `<prefix><n>`, numbered over every marker, square or not). The width is the
    side less `pin_extra_width` twice, snapped to 2 nm; `port_type` only picks
    the prefix, and the port is optical, as gdsfactory 9.51 writes it.

    gdsfactory 9.51's own function raises `AttributeError` before adding a
    port (it reads `.polygons` off an extracted cell, which has none); gdsfactory10
    runs the body that code describes.

    Args:
        component: to read polygons from and to write ports to.
        pin_layer: for port markers.
        port_layer: for the new created port.
        orientation: in degrees 90 north, 0 east, 180 west, 270 south.
        min_pin_area_um2: ignores pins with area smaller than min_pin_area_um2.
        max_pin_area_um2: ignore pins for area above certain size.
        pin_extra_width: 2*offset from pin to straight.
        port_names: names of the ports (defaults to {i}).
        port_name_prefix: defaults to 'o' for optical and 'e' for electrical.
        port_type: optical, electrical.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_ports import add_ports_from_markers_square

        c = gf.Component()
        c.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(1, 10))
        add_ports_from_markers_square(c, pin_layer=(1, 10), port_layer=(1, 0))
        [p.name for p in c.ports]
        ```
    """
    from gdsfactory.pdk import get_layer_tuple
    from gdsfactory.snap import snap_to_grid

    port_name_prefix = port_name_prefix or ("o" if port_type == "optical" else "e")
    pin = get_layer_tuple(pin_layer)
    port_markers = component.get_polygons(by="tuple", layers=[pin]).get(pin, [])
    port_names = list(
        port_names or [f"{port_name_prefix}{i + 1}" for i in range(len(port_markers))]
    )
    layer = get_layer_tuple(port_layer or pin_layer)

    for port_name, p in zip(port_names, port_markers, strict=False):
        points = np.asarray(p, dtype=float)
        xmin, ymin = points.min(axis=0)
        xmax, ymax = points.max(axis=0)
        x, y = (xmin + xmax) / 2, (ymin + ymax) / 2

        dy = snap_to_grid(ymax - ymin)
        dx = snap_to_grid(xmax - xmin)
        width = dx - pin_extra_width
        width = np.round((width - pin_extra_width) / _SNAP_WIDTH) * _SNAP_WIDTH

        if dx == dy and max_pin_area_um2 > dx * dy > min_pin_area_um2:
            component.add_port(
                port_name,
                center=(float(x), float(y)),
                width=float(width),
                orientation=orientation,
                layer=layer,
                port_type="optical",
            )
    return component


@mirrors("gdsfactory.add_ports.add_ports_from_siepic_pins")
def add_ports_from_siepic_pins(
    component: Component,
    pin_layer: LayerSpec = "PORT",
    port_layer: LayerSpec | None = None,
    port_type: str = "optical",
) -> Component:
    """Add a port at each SiEPIC pin path's center, as gdsfactory9's.

    Re-modeled: the pin paths come from the Rust `Component.paths()`, and the
    orientation is the path's direction in degrees. The requested port
    type determines the port's domain.

    Args:
        component: component.
        pin_layer: layer for optical pins.
        port_layer: layer for optical ports.
        port_type: optical, electrical.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_pin_path
        from gdsfactory.add_ports import add_ports_from_siepic_pins

        c = gf.Component()
        ref = c << gf.components.straight(length=10)
        add_pin_path(c, ref.ports["o1"], layer=(1, 10))
        add_ports_from_siepic_pins(c, pin_layer=(1, 10), port_layer=(1, 0))
        [p.name for p in c.ports]
        ```
    """
    from gdsfactory.pdk import get_layer_tuple

    pin = get_layer_tuple(pin_layer)
    layer = get_layer_tuple(pin_layer if port_layer is None else port_layer)
    prefix = "o" if port_type == "optical" else "e"
    existing = {p.name: p for p in component.ports}
    dbu = float(component.kcl.dbu)
    for i, (width, points) in enumerate(component.paths(pin)):
        if len(points) < 2:
            continue
        p1, p2 = points[0], points[-1]
        vx, vy = p2[0] - p1[0], p2[1] - p1[1]
        if vx == vy == 0:
            raise ValueError(
                "a pin path needs distinct endpoints to define its orientation"
            )
        orientation = float(np.degrees(np.arctan2(vy, vx))) % 360
        name = f"{prefix}{i + 1}"
        center = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        if name in existing:
            # Metadata may already describe this pin. Do not create a
            # duplicate or discard the richer profile in favor of a marker.
            port = existing[name]
            direction = np.radians(port.orientation)
            ux, uy = np.cos(direction), np.sin(direction)
            if (
                round(port.x / dbu) == round(center[0] / dbu)
                and round(port.y / dbu) == round(center[1] / dbu)
                and round(port.width / dbu) == round(width / dbu)
                and (port_layer is None or port.layer == layer)
                and port.port_type == port_type
                and vx * ux + vy * uy > 0
                # Each endpoint is independently rounded by at most half
                # a grid step on each axis.
                and abs(vx * uy - vy * ux) <= dbu * (abs(uy) + abs(ux))
            ):
                continue
            raise ValueError(f"pin path conflicts with existing port {name!r}")
        component.add_port(
            name,
            center=center,
            angle=orientation,
            width=width,
            layer=layer,
            port_type=port_type,
        )
    return component


@mirrors("gdsfactory.add_ports.add_ports_from_labels")
def add_ports_from_labels(
    component: Component,
    port_width: float,
    port_layer: LayerSpec,
    xcenter: float | None = None,
    port_name_prefix: str | None = None,
    port_type: str = "optical",
    get_name_from_label: bool = False,
    layer_label: LayerSpec | None = None,
    fail_on_duplicates: bool = False,
    port_orientation: AngleInDegrees = 0,
    guess_port_orientation: bool = True,
    port_filter_prefix: str | None = None,
    skip_duplicates: bool = False,
) -> Component:
    """Add a port at each label's position, as gdsfactory9's.

    Re-modeled: the port is built from a `cross_section(width=port_width,
    layer=port_layer)` (gdsfactory10 ports carry no `layer`) with `port_type` set on
    each port, read through the Rust `Component.labels()`.

    Args:
        component: to read polygons from and to write ports to.
        port_width: for ports.
        port_layer: for the new created port.
        xcenter: center of the component, for guessing port orientation.
        port_name_prefix: defaults to 'o' for optical and 'e' for electrical.
        port_type: optical, electrical.
        get_name_from_label: uses the label text as port name.
        layer_label: layer for the label.
        fail_on_duplicates: raises ValueError for duplicated port names. if False adds incremental suffix (1, 2 ...) to port name.
        port_orientation: None for electrical ports.
        guess_port_orientation: assumes right: 0, left: 180, top: 90, bot: 270.
        port_filter_prefix: prefix for the port name.
        skip_duplicates: if True skips ports with the same name.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_ports import add_ports_from_labels

        c = gf.Component()
        c.add_label(text="o1", position=(0, 0), layer=(66, 0))
        add_ports_from_labels(c, port_width=0.5, port_layer=(1, 0), layer_label=(66, 0))
        [p.name for p in c.ports]
        ```
    """
    from gdsfactory.cross_section.utils import cross_section as _cross_section
    from gdsfactory.pdk import get_layer_tuple

    port_name_prefix = port_name_prefix or ("o" if port_type == "optical" else "e")
    layer_label = layer_label or port_layer
    layer = get_layer_tuple(layer_label)
    xc = xcenter if xcenter is not None else component.center[0]
    yc = component.center[1]
    profile = _cross_section(width=port_width, layer=port_layer, port_type=port_type)

    port_name_to_index: dict[str, int] = {}
    label_names = set()
    for i, (text, dx, dy, label_layer, datatype) in enumerate(component.labels()):
        if (label_layer, datatype) != tuple(layer):
            continue
        if skip_duplicates and text in label_names:
            continue
        label_names.add(text)
        if port_filter_prefix and not text.startswith(port_filter_prefix):
            continue
        port_name = text if get_name_from_label else f"{port_name_prefix}{i + 1}"
        orientation = port_orientation
        if guess_port_orientation:
            if dx > xc:
                orientation = 0
            elif dx < xc:
                orientation = 180
            elif dy > yc:
                orientation = 90
            elif dy < yc:
                orientation = 270
        if fail_on_duplicates and port_name in component.ports:
            raise ValueError(
                f"port {port_name!r} already in {[p.name for p in component.ports]}."
            )
        if get_name_from_label and port_name in component.ports:
            port_name_to_index[port_name] = port_name_to_index.get(port_name, 0) + 1
            port_name = f"{port_name}{port_name_to_index[port_name]}"
        component.add_port(
            name=port_name,
            x=dx,
            y=dy,
            angle=orientation,
            cross_section=profile,
            port_type=port_type,
        )
    return component
