"""Route a set of ports to one side."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Annotated

import numpy as np
from numpy.typing import NDArray

from gdsfactory import _gdsf
from gdsfactory._migration import MirrorAdded, MirrorTypeDivergence, mirrors

from .route_bundle import route_bundle

if TYPE_CHECKING:
    from typing import Literal, Sequence

    from gdsfactory._gdsf import Component
    from gdsfactory.routing.route_bundle import Route as PlacedRoute
    from gdsfactory.typings import (
        ComponentSpec,
        Coordinates,
        CrossSectionSpec,
        LayerSpec,
        Ports,
    )


__all__ = [
    "route_ports_to_side",
    "route_ports_to_x",
    "route_ports_to_y",
    "sort_key_west_to_east",
    "sort_key_east_to_west",
    "sort_key_south_to_north",
    "sort_key_north_to_south",
]


def sort_key_west_to_east(port: _gdsf.Port) -> float:
    return port.x


def sort_key_east_to_west(port: _gdsf.Port) -> float:
    return -port.x


def sort_key_south_to_north(port: _gdsf.Port) -> float:
    return port.y


def sort_key_north_to_south(port: _gdsf.Port) -> float:
    return -port.y


def _taper_room(ports: Ports, cross_section: CrossSectionSpec) -> float:
    """The length of the longest taper that `auto_taper` places on `ports`."""
    from .route_bundle import _tapered_ends

    return max(
        (
            math.dist(end.port.center, end.far.center)
            for end in _tapered_ends(list(ports), cross_section)
        ),
        default=0.0,
    )


@mirrors(
    "gdsfactory.routing.route_ports_to_side",
    alternative={
        "layer": "cross_section",
        "route_width": "cross_section",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching",
        "auto_taper_taper": "deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port1": "each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well",
        "port2": "each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well",
        "port_type": "a route's port type is its cross-section's domain",
        "raise_on_error": "gdsfactory10 routes place or raise \u2014 there is no error policy",
        "router": "use route_bundle_electrical for the electrical model",
    },
    pending=(
        "min_straight_taper",
        "path_length_matching_config",
        "sbend",
        "taper",
    ),
    type_divergence={
        "return": "gdsfactory10 returns (list[Spine] routes, port_coords) (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's tuple[list[ManhattanRoute], list[kf.DPort]]",
    },
    adds=(
        "backward_port_side_split_index",
        "bboxes",
        "bend",
        "config",
        "dx_start",
        "dy_start",
        "end_straight_length",
        "extend_bottom",
        "extend_left",
        "extend_right",
        "extend_top",
        "extension_length",
        "radius",
        "separation",
        "sort_ports",
        "start_straight_length",
        "straight",
        "x0_left",
        "x0_right",
        "y0_bottom",
        "y0_top",
    ),
)
def route_ports_to_side(
    component: Component,
    cross_section: CrossSectionSpec,
    ports: Ports | None = None,
    side: Literal["north", "east", "south", "west"] = "north",
    x: float | None | Literal["east", "west"] = None,
    y: float | None | Literal["north", "south"] = None,
    separation: Annotated[float, MirrorAdded] = 10.0,
    radius: Annotated[float, MirrorAdded] = 10.0,
    extension_length: Annotated[float, MirrorAdded] = 0.0,
    extend_bottom: Annotated[float, MirrorAdded] = 0.0,
    extend_top: Annotated[float, MirrorAdded] = 0.0,
    extend_left: Annotated[float, MirrorAdded] = 0.0,
    extend_right: Annotated[float, MirrorAdded] = 0.0,
    y0_bottom: Annotated[float | None, MirrorAdded] = None,
    y0_top: Annotated[float | None, MirrorAdded] = None,
    x0_left: Annotated[float | None, MirrorAdded] = None,
    x0_right: Annotated[float | None, MirrorAdded] = None,
    backward_port_side_split_index: Annotated[int, MirrorAdded] = 0,
    start_straight_length: Annotated[float, MirrorAdded] = 0.01,
    dx_start: Annotated[float | None, MirrorAdded] = None,
    dy_start: Annotated[float | None, MirrorAdded] = None,
    bend: Annotated[ComponentSpec | None, MirrorAdded] = None,
    straight: Annotated[ComponentSpec | None, MirrorAdded] = None,
    end_straight_length: Annotated[float, MirrorAdded] = 0.0,
    bboxes: Annotated[tuple[float, ...], MirrorAdded] = (),
    sort_ports: Annotated[bool, MirrorAdded] = False,
    config: Annotated[dict[str, object] | None, MirrorAdded] = None,
    waypoints: Coordinates | None = None,
    steps: Sequence[dict[str, float]] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    layer_label: LayerSpec | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
    auto_taper: bool = True,
) -> Annotated[
    tuple[list[PlacedRoute], NDArray[np.float64]],
    MirrorTypeDivergence(
        "gdsfactory10 returns (list[Spine] routes, port_coords) (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's tuple[list[ManhattanRoute], list[kf.DPort]]"
    ),
]:
    """Legacy · gdsfactory9. Route ports to a given side.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    Returns the spines and the new ports as an `(N, 3)` `float64` array of
    `(x, y, angle)` anchors (gdsfactory10 ports are read-only). `side` is one of
    `"north"`, `"south"`, `"east"`, `"west"`.

    Args:
        component: component to route.
        cross_section: cross_section to use for routing.
        ports: ports to route to a side.
        side: 'north', 'south', 'east' or 'west'.
        x: position to route ports for east/west. None, uses most east/west value.
        y: position to route ports for south/north. None, uses most north/south value.
        separation: [adds] in um. extend_bottom/extend_top for east/west routing. extend_left, extend_right for south/north routing.
        radius: [adds] in um.
        extension_length: [adds] Extension length.
        extend_bottom: [adds] Extend bottom.
        extend_top: [adds] Extend top.
        extend_left: [adds] Extend left.
        extend_right: [adds] Extend right.
        y0_bottom: [adds] Y0 bottom.
        y0_top: [adds] Y0 top.
        x0_left: [adds] X0 left.
        x0_right: [adds] X0 right.
        backward_port_side_split_index: [adds] Backward port side split index.
        start_straight_length: [adds] Start straight length.
        dx_start: [adds] Dx start.
        dy_start: [adds] Dy start.
        bend: [adds] Bend.
        straight: [adds] Straight.
        end_straight_length: [adds] End straight length.
        bboxes: [adds] Bboxes.
        sort_ports: [adds] Sort ports.
        config: [adds] Optional gdsfactory10 route materializer configuration.
        waypoints: passed to each port's `route_bundle` call, as gdsfactory9's `**kwargs`.
        steps: passed to each port's `route_bundle` call; relative to that port.
        start_angles: passed to each port's `route_bundle` call.
        end_angles: passed to each port's `route_bundle` call; overrides the side anchor's direction.
        layer_label: passed to each port's `route_bundle` call: labels each route with its length.
        show_waypoints: passed to each port's `route_bundle` call; needs layer_marker.
        layer_marker: passed to each port's `route_bundle` call.
        auto_taper: if True, tapers each port to the width of `cross_section`; the default positions leave room for the longest taper.

    gdsfactory9 Args:
        layer: [alternative -> cross_section] the route's layer is its cross-section's.
        route_width: [alternative -> cross_section] the route's width is its cross-section's.
        allow_layer_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce layer matching.
        allow_type_mismatch: [removed] a route's port type is its cross-section's domain.
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching.
        auto_taper_taper: [removed] deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model.
        collision_check_layers: [removed] gdsfactory10 routes do not collision-check.
        constraints: [removed] kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        name: [removed] only names kfactory constraints, which gdsfactory10 does not have.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port1: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well.
        port2: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well.
        port_type: [removed] a route's port type is its cross-section's domain.
        raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
        router: [removed] use route_bundle_electrical for the electrical model.
        min_straight_taper: [pending] as `route_bundle`: only meaningful with taper.
        path_length_matching_config: [pending] as `route_bundle`: the bundle planner has no path-length-matching pass yet.
        sbend: [pending] as `route_bundle`: the bundle planner has no S-bend fallback yet.
        taper: [pending] as `route_bundle`: long straights are not widened yet.

    Returns:
        [type_divergence: gdsfactory10 returns (list[Spine] routes, port_coords) (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's tuple[list[ManhattanRoute], list[kf.DPort]]] Result of type `tuple[list[Spine], NDArray[np.float64]]`.

    Example:
        ```gdsf
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.Component()
        ref = c << gf.components.mmi1x2()
        gf.routing.route_ports_to_side(c, gf.cross_section.strip(), ports=list(ref.ports), side="north")
        c.plot()
        ```
    """
    if not ports:
        return [], np.empty((0, 3), dtype=np.float64)

    if side in {"north", "south"}:
        return route_ports_to_y(
            component,
            ports,
            cross_section,
            y=(y if y is not None else side),
            side=side,
            separation=separation,
            radius=radius,
            extension_length=extension_length,
            extend_left=extend_left,
            extend_right=extend_right,
            x0_left=x0_left,
            x0_right=x0_right,
            backward_port_side_split_index=backward_port_side_split_index,
            start_straight_length=start_straight_length,
            dx_start=dx_start,
            dy_start=dy_start,
            bend=bend,
            straight=straight,
            end_straight_length=end_straight_length,
            bboxes=bboxes,
            sort_ports=sort_ports,
            config=config,
            waypoints=waypoints,
            steps=steps,
            start_angles=start_angles,
            end_angles=end_angles,
            layer_label=layer_label,
            show_waypoints=show_waypoints,
            layer_marker=layer_marker,
            auto_taper=auto_taper,
        )
    if side in {"east", "west"}:
        return route_ports_to_x(
            component,
            ports,
            cross_section,
            x=(x if x is not None else side),
            side=side,
            separation=separation,
            radius=radius,
            extension_length=extension_length,
            extend_bottom=extend_bottom,
            extend_top=extend_top,
            y0_bottom=y0_bottom,
            y0_top=y0_top,
            backward_port_side_split_index=backward_port_side_split_index,
            start_straight_length=start_straight_length,
            dx_start=dx_start,
            dy_start=dy_start,
            bend=bend,
            straight=straight,
            end_straight_length=end_straight_length,
            bboxes=bboxes,
            sort_ports=sort_ports,
            config=config,
            waypoints=waypoints,
            steps=steps,
            start_angles=start_angles,
            end_angles=end_angles,
            layer_label=layer_label,
            show_waypoints=show_waypoints,
            layer_marker=layer_marker,
            auto_taper=auto_taper,
        )
    raise ValueError(f"side={side} must be 'north', 'south', 'east' or 'west'")


@mirrors(
    "gdsfactory.routing.route_ports_to_x",
    alternative={
        "layer": "cross_section",
        "route_width": "cross_section",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching",
        "auto_taper_taper": "deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port1": "each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well",
        "port2": "each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well",
        "port_type": "a route's port type is its cross-section's domain",
        "raise_on_error": "gdsfactory10 routes place or raise \u2014 there is no error policy",
        "router": "use route_bundle_electrical for the electrical model",
    },
    pending=(
        "min_straight_taper",
        "path_length_matching_config",
        "sbend",
        "taper",
    ),
    type_divergence={
        "return": "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]",
    },
    adds=("bboxes", "bend", "config", "end_straight_length", "sort_ports", "straight"),
)
def route_ports_to_x(
    component: Component,
    ports: Ports,
    cross_section: CrossSectionSpec,
    x: float | Literal["east", "west"] = "east",
    separation: float = 10.0,
    radius: float = 10.0,
    extend_bottom: float = 0.0,
    extend_top: float = 0.0,
    extension_length: float = 0.0,
    y0_bottom: float | None = None,
    y0_top: float | None = None,
    backward_port_side_split_index: int = 0,
    start_straight_length: float = 0.01,
    dx_start: float | None = None,
    dy_start: float | None = None,
    side: Literal["east", "west"] = "east",
    bend: Annotated[ComponentSpec | None, MirrorAdded] = None,
    straight: Annotated[ComponentSpec | None, MirrorAdded] = None,
    end_straight_length: Annotated[float, MirrorAdded] = 0.0,
    bboxes: Annotated[tuple[float, ...], MirrorAdded] = (),
    sort_ports: Annotated[bool, MirrorAdded] = False,
    config: Annotated[dict[str, object] | None, MirrorAdded] = None,
    waypoints: Coordinates | None = None,
    steps: Sequence[dict[str, float]] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    layer_label: LayerSpec | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
    auto_taper: bool = True,
) -> Annotated[
    tuple[list[PlacedRoute], NDArray[np.float64]],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]"
    ),
]:
    """Legacy · gdsfactory9. Route ports to a vertical side.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    Args:
        component: component to route.
        ports: reasonably well behaved list of ports. ports facing north ports are norther than any other ports ports facing south ports are souther ... ports facing west ports are the wester ... ports facing east ports are the easter ...
        cross_section: cross_section to use for routing.
        x: float or string. if float: x coordinate to which the ports will be routed if string: "east" -> route to east if string: "west" -> route to west.
        separation: in um.
        radius: in um.
        extend_bottom: in um.
        extend_top: in um.
        extension_length: in um.
        y0_bottom: in um.
        y0_top: in um.
        backward_port_side_split_index: integer represents and index in the list of backwards ports (bottom to top) all ports with an index strictly lower or equal are routed bottom all ports with an index larger or equal are routed top.
        start_straight_length: in um.
        dx_start: override minimum starting x distance.
        dy_start: override minimum starting y distance.
        side: "east" or "west".
        bend: [adds] Bend.
        straight: [adds] Straight.
        end_straight_length: [adds] End straight length.
        bboxes: [adds] Bboxes.
        sort_ports: [adds] Sort ports.
        config: [adds] Optional gdsfactory10 route materializer configuration.
        waypoints: passed to each port's `route_bundle` call, as gdsfactory9's `**kwargs`.
        steps: passed to each port's `route_bundle` call; relative to that port.
        start_angles: passed to each port's `route_bundle` call.
        end_angles: passed to each port's `route_bundle` call; overrides the side anchor's direction.
        layer_label: passed to each port's `route_bundle` call: labels each route with its length.
        show_waypoints: passed to each port's `route_bundle` call; needs layer_marker.
        layer_marker: passed to each port's `route_bundle` call.
        auto_taper: if True, tapers each port to the width of `cross_section`; the default positions leave room for the longest taper.

    gdsfactory9 Args:
        layer: [alternative -> cross_section] the route's layer is its cross-section's.
        route_width: [alternative -> cross_section] the route's width is its cross-section's.
        allow_layer_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce layer matching.
        allow_type_mismatch: [removed] a route's port type is its cross-section's domain.
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching.
        auto_taper_taper: [removed] deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model.
        collision_check_layers: [removed] gdsfactory10 routes do not collision-check.
        constraints: [removed] kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        name: [removed] only names kfactory constraints, which gdsfactory10 does not have.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port1: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well.
        port2: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well.
        port_type: [removed] a route's port type is its cross-section's domain.
        raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
        router: [removed] use route_bundle_electrical for the electrical model.
        min_straight_taper: [pending] as `route_bundle`: only meaningful with taper.
        path_length_matching_config: [pending] as `route_bundle`: the bundle planner has no path-length-matching pass yet.
        sbend: [pending] as `route_bundle`: the bundle planner has no S-bend fallback yet.
        taper: [pending] as `route_bundle`: long straights are not widened yet.

    Returns:
        [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `tuple[list[Spine], NDArray[np.float64]]`.

    Example:
        ```gdsf
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.Component()
        ref = c << gf.components.mmi1x2()
        gf.routing.route_ports_to_x(c, list(ref.ports), gf.cross_section.strip(), x="east")
        c.plot()
        ```
    """
    ports = list(ports)
    north_ports = [p for p in ports if round(p.orientation) == 90]
    south_ports = [p for p in ports if round(p.orientation) == 270]
    east_ports = [p for p in ports if round(p.orientation) == 0]
    west_ports = [p for p in ports if round(p.orientation) == 180]

    epsilon = 1.0
    a = epsilon + max(radius, separation)
    if auto_taper:
        a += _taper_room(ports, cross_section)
    bx = epsilon + max(radius, dx_start) if dx_start else a
    by = epsilon + max(radius, dy_start) if dy_start else a

    xs = [p.x for p in ports]
    ys = [p.y for p in ports]

    if y0_bottom is None:
        y0_bottom = min(ys) - by
    y0_bottom -= extend_bottom
    if y0_top is None:
        y0_top = max(ys) + (max(radius, dy_start) if dy_start else a)
    y0_top += extend_top

    if x == "west" and extension_length > 0:
        extension_length = -extension_length
    if x == "east":
        x = max(xs) + bx
    elif x == "west":
        x = min(xs) - bx

    if x < min(xs):
        forward_ports, backward_ports, angle = west_ports, east_ports, 0
        sort_key_north = sort_key_south = sort_key_west_to_east
    elif x > max(xs):
        forward_ports, backward_ports, angle = east_ports, west_ports, 180
        sort_key_north = sort_key_south = sort_key_east_to_west
    else:
        raise ValueError("x should be either to the east or to the west of all ports")

    north_ports.sort(key=sort_key_north)
    south_ports.sort(key=sort_key_south)
    forward_ports.sort(key=sort_key_south_to_north)
    backward_ports.sort(key=sort_key_south_to_north)
    backward_south = backward_ports[:backward_port_side_split_index]
    backward_north = backward_ports[backward_port_side_split_index:]
    backward_south.sort(key=sort_key_south_to_north)
    backward_north.sort(key=sort_key_north_to_south)

    routes = []
    new_ports = []

    def add_port(
        port: _gdsf.Port, y: float, ssl: float = start_straight_length
    ) -> None:
        if side == "west":
            new_angle = 0
        elif side == "east":
            new_angle = 180
        else:
            raise ValueError(f"{side=} should be either 'west' or 'east'")
        new_port = (x + extension_length, y, new_angle)
        routes.extend(
            route_bundle(
                component,
                port,
                new_port,
                start_straight_length=ssl,
                radius=radius,
                cross_section=cross_section,
                bend=bend,
                straight=straight,
                end_straight_length=end_straight_length,
                bboxes=bboxes,
                sort_ports=sort_ports,
                config=config,
                waypoints=waypoints,
                steps=steps,
                start_angles=start_angles,
                end_angles=end_angles,
                layer_label=layer_label,
                show_waypoints=show_waypoints,
                layer_marker=layer_marker,
                auto_taper=auto_taper,
            )
        )
        new_ports.append((new_port[0], new_port[1], (new_angle + 180) % 360))

    y_optical_bot = y0_bottom
    for p in south_ports:
        add_port(p, y_optical_bot)
        y_optical_bot -= separation

    for p in forward_ports:
        add_port(p, p.y)

    y_optical_top = y0_top
    for p in north_ports:
        add_port(p, y_optical_top)
        y_optical_top += separation

    max_x, min_x = max(xs), min(xs)
    for p in backward_north:
        if angle == 0 and p.x < max_x:
            section = max_x - p.x
        elif angle == 180 and p.x > min_x:
            section = p.x - min_x
        else:
            section = 0
        add_port(p, y_optical_top, ssl=start_straight_length + section)
        y_optical_top += separation
        start_straight_length += separation

    for p in backward_south:
        if angle == 0 and p.x < max_x:
            section = max_x - p.x
        elif angle == 180 and p.x > min_x:
            section = p.x - min_x
        else:
            section = 0
        add_port(p, y_optical_bot, ssl=start_straight_length + section)
        y_optical_bot -= separation
        start_straight_length += separation

    return routes, np.asarray(new_ports, dtype=np.float64).reshape((-1, 3))


@mirrors(
    "gdsfactory.routing.route_ports_to_y",
    alternative={
        "layer": "cross_section",
        "route_width": "cross_section",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching",
        "auto_taper_taper": "deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port1": "each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well",
        "port2": "each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well",
        "port_type": "a route's port type is its cross-section's domain",
        "raise_on_error": "gdsfactory10 routes place or raise \u2014 there is no error policy",
        "router": "use route_bundle_electrical for the electrical model",
    },
    pending=(
        "min_straight_taper",
        "path_length_matching_config",
        "sbend",
        "taper",
    ),
    type_divergence={
        "return": "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]",
    },
    adds=("bboxes", "bend", "config", "end_straight_length", "sort_ports", "straight"),
)
def route_ports_to_y(
    component: Component,
    ports: Ports,
    cross_section: CrossSectionSpec,
    y: float | Literal["north", "south"] = "north",
    separation: float = 10.0,
    radius: float = 10.0,
    x0_left: float | None = None,
    x0_right: float | None = None,
    extension_length: float = 0.0,
    extend_left: float = 0.0,
    extend_right: float = 0.0,
    backward_port_side_split_index: int = 0,
    start_straight_length: float = 0.01,
    dx_start: float | None = None,
    dy_start: float | None = None,
    side: Literal["north", "south"] = "north",
    bend: Annotated[ComponentSpec | None, MirrorAdded] = None,
    straight: Annotated[ComponentSpec | None, MirrorAdded] = None,
    end_straight_length: Annotated[float, MirrorAdded] = 0.0,
    bboxes: Annotated[tuple[float, ...], MirrorAdded] = (),
    sort_ports: Annotated[bool, MirrorAdded] = False,
    config: Annotated[dict[str, object] | None, MirrorAdded] = None,
    waypoints: Coordinates | None = None,
    steps: Sequence[dict[str, float]] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    layer_label: LayerSpec | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
    auto_taper: bool = True,
) -> Annotated[
    tuple[list[PlacedRoute], NDArray[np.float64]],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]"
    ),
]:
    """Legacy · gdsfactory9. Route ports to a horizontal side.

    For new routes, plan with `gf.plan` and call the materializer: `mat(c, spines)`.

    Args:
        component: component to route.
        ports: reasonably well behaved list of ports. ports facing north ports are norther than any other ports ports facing south ports are souther ... ports facing west ports are the wester ... ports facing east ports are the easter ...
        cross_section: cross_section to use for routing.
        y: float or string. if float: y coordinate to which the ports will be routed if string: "north" -> route to north if string: "south" -> route to south.
        separation: in um.
        radius: in um.
        x0_left: in um.
        x0_right: in um.
        extension_length: in um.
        extend_left: in um.
        extend_right: in um.
        backward_port_side_split_index: integer this integer represents and index in the list of backwards ports (sorted from left to right) all ports with an index strictly larger are routed right all ports with an index lower or equal are routed left.
        start_straight_length: in um.
        dx_start: override minimum starting x distance.
        dy_start: override minimum starting y distance.
        side: "north" or "south".
        bend: [adds] Bend.
        straight: [adds] Straight.
        end_straight_length: [adds] End straight length.
        bboxes: [adds] Bboxes.
        sort_ports: [adds] Sort ports.
        config: [adds] Optional gdsfactory10 route materializer configuration.
        waypoints: passed to each port's `route_bundle` call, as gdsfactory9's `**kwargs`.
        steps: passed to each port's `route_bundle` call; relative to that port.
        start_angles: passed to each port's `route_bundle` call.
        end_angles: passed to each port's `route_bundle` call; overrides the side anchor's direction.
        layer_label: passed to each port's `route_bundle` call: labels each route with its length.
        show_waypoints: passed to each port's `route_bundle` call; needs layer_marker.
        layer_marker: passed to each port's `route_bundle` call.
        auto_taper: if True, tapers each port to the width of `cross_section`; the default positions leave room for the longest taper.

    gdsfactory9 Args:
        layer: [alternative -> cross_section] the route's layer is its cross-section's.
        route_width: [alternative -> cross_section] the route's width is its cross-section's.
        allow_layer_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce layer matching.
        allow_type_mismatch: [removed] a route's port type is its cross-section's domain.
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching.
        auto_taper_taper: [removed] deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model.
        collision_check_layers: [removed] gdsfactory10 routes do not collision-check.
        constraints: [removed] kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        name: [removed] only names kfactory constraints, which gdsfactory10 does not have.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port1: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well.
        port2: [removed] each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well.
        port_type: [removed] a route's port type is its cross-section's domain.
        raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
        router: [removed] use route_bundle_electrical for the electrical model.
        min_straight_taper: [pending] as `route_bundle`: only meaningful with taper.
        path_length_matching_config: [pending] as `route_bundle`: the bundle planner has no path-length-matching pass yet.
        sbend: [pending] as `route_bundle`: the bundle planner has no S-bend fallback yet.
        taper: [pending] as `route_bundle`: long straights are not widened yet.

    Returns:
        [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `tuple[list[Spine], NDArray[np.float64]]`.

    Example:
        ```gdsf
        # Legacy · gdsfactory9
        import gdsfactory as gf

        c = gf.Component()
        ref = c << gf.components.mmi1x2()
        gf.routing.route_ports_to_y(c, list(ref.ports), gf.cross_section.strip(), y="north")
        c.plot()
        ```
    """
    ports = list(ports)
    if y == "south" and extension_length > 0:
        extension_length = -extension_length

    da = 45
    north_ports = [p for p in ports if 90 - da < p.orientation < 90 + da]
    south_ports = [p for p in ports if 270 - da < p.orientation < 270 + da]
    east_ports = [p for p in ports if p.orientation < da or p.orientation > 360 - da]
    west_ports = [p for p in ports if 180 - da < p.orientation < 180 + da]

    epsilon = 1.0
    a = radius + max(radius, separation)
    if auto_taper:
        a += _taper_room(ports, cross_section)
    bx = epsilon + max(radius, dx_start) if dx_start else a
    by = epsilon + max(radius, dy_start) if dy_start else a

    xs = [p.x for p in ports]
    ys = [p.y for p in ports]

    if x0_left is None:
        x0_left = min(xs) - bx
    x0_left -= extend_left
    if x0_right is None:
        x0_right = max(xs) + (max(radius, dx_start) if dx_start else a)
    x0_right += extend_right

    if y == "north":
        y_float = (
            max(p.y + a * abs(math.cos(math.radians(p.orientation))) for p in ports)
            + by
        )
    elif y == "south":
        y_float = (
            min(p.y - a * abs(math.cos(math.radians(p.orientation))) for p in ports)
            - by
        )
    else:
        y_float = y

    if y_float <= min(ys):
        forward_ports, backward_ports = south_ports, north_ports
        sort_key_east = sort_key_west = sort_key_south_to_north
    elif y_float >= max(ys):
        forward_ports, backward_ports = north_ports, south_ports
        sort_key_west = sort_key_east = sort_key_north_to_south
    else:
        raise ValueError("y should be either to the north or to the south of all ports")

    west_ports.sort(key=sort_key_west)
    east_ports.sort(key=sort_key_east)
    forward_ports.sort(key=sort_key_west_to_east)
    backward_ports.sort(key=sort_key_east_to_west)
    backward_ports.sort(key=sort_key_west_to_east)
    backward_west = backward_ports[:backward_port_side_split_index]
    backward_east = backward_ports[backward_port_side_split_index:]
    backward_west.sort(key=sort_key_west_to_east)
    backward_east.sort(key=sort_key_east_to_west)

    routes = []
    new_ports = []

    def add_port(
        port: _gdsf.Port, x: float, ssl: float = start_straight_length
    ) -> None:
        if side == "south":
            new_angle = 90
        elif side == "north":
            new_angle = 270
        else:
            raise ValueError(f"{side=} should be either 'south' or 'north'")
        new_port = (x, y_float + extension_length, new_angle)
        if (new_port[0] - port.x) ** 2 + (new_port[1] - port.y) ** 2 < 1:
            new_ports.append((new_port[0], new_port[1], (new_angle + 180) % 360))
            return
        routes.extend(
            route_bundle(
                component,
                port,
                new_port,
                start_straight_length=ssl,
                radius=radius,
                cross_section=cross_section,
                bend=bend,
                straight=straight,
                end_straight_length=end_straight_length,
                bboxes=bboxes,
                sort_ports=sort_ports,
                config=config,
                waypoints=waypoints,
                steps=steps,
                start_angles=start_angles,
                end_angles=end_angles,
                layer_label=layer_label,
                show_waypoints=show_waypoints,
                layer_marker=layer_marker,
                auto_taper=auto_taper,
            )
        )
        new_ports.append((new_port[0], new_port[1], (new_angle + 180) % 360))

    x_optical_left = x0_left
    for p in west_ports:
        add_port(p, x_optical_left)
        x_optical_left -= separation

    for p in forward_ports:
        add_port(p, p.x)

    x_optical_right = x0_right
    for p in east_ports:
        add_port(p, x_optical_right)
        x_optical_right += separation

    section = start_straight_length
    for p in backward_east:
        add_port(p, x_optical_right, ssl=section)
        x_optical_right += separation
        section += separation

    section = start_straight_length
    for p in backward_west:
        add_port(p, x_optical_left, ssl=section)
        x_optical_left -= separation
        section += separation

    return routes, np.asarray(new_ports, dtype=np.float64).reshape((-1, 3))
