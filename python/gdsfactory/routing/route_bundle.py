"""Bundle conveniences: `route_bundle` and `route_bundle_electrical`.

A bundle is a loop of single routes: each pair of ports gets a
`route_single` (or `route_single_electrical`) backbone. With a `config`, the
bundle's port-ended spines are materialized together through one `gf.route`
call. No multi-route type is introduced.

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, TypedDict, TypeGuard, cast

import numpy as np
from numpy.typing import NDArray

import gdsfactory as gf
from gdsfactory._gdsf import Bounds
from gdsfactory._materializers import Spine
from gdsfactory._migration import (
    MirrorAdded,
    MirrorAlternative,
    MirrorTypeDivergence,
    mirrors,
)
from gdsfactory._routes import _default_radius

from ._smart import _Box, _Router, route_smart
from ._trans import _dbu, _trans_of, _um
from .route_single import _bend_radius, _spine_between, _without_collinear

if TYPE_CHECKING:
    from typing import Sequence

    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import (
        BoundingBox,
        ComponentSpec,
        Coordinate,
        Coordinates,
        CrossSectionSpec,
        LayerSpec,
        Pin,
        Port,
        Ports,
    )


__all__ = [
    "OpticalManhattanRoute",
    "Route",
    "TOLERANCE",
    "get_min_spacing",
    "route_bundle",
    "route_bundle_electrical",
    "route_bundle_from_waypoints",
]


@dataclass(eq=False)
class Route:
    """A placed route: the `gf.Spine` it covers and what was placed on it.

    A route *holds* its spine instead of being one. A `gf.Spine` is work a
    materializer still has to place; a `Route` is already in the component.
    The passes and `gf.route` take spines only, so a finished route is never
    placed a second time by mistake; `route.spine` places the same polyline
    again on purpose.

    `points`, `start`, `end`, `length` and `uniform` are the spine's;
    `backbone`, `start_port` and `end_port` are gdsfactory9's names for them.
    `length` is the polyline length in microns; `route_length` is the length
    gdsfactory9's route reports. `instances` and `n_bend90` are what was
    placed.
    """

    spine: Spine
    instances: tuple[gf.Instance, ...] = ()
    n_bend90: int = 0
    # The layer and width `route_length` is measured on (kfactory's rule).
    layer: gt.LayerSpec | None = None
    width: float | None = None
    # An explicit `route_length` (an all-angle or Dubins route, µm).
    _length: float | None = field(default=None, repr=False)

    @property
    def points(self) -> np.ndarray:
        """The spine's points: an `(N, 2)` read-only array, in microns."""
        return self.spine.points

    @property
    def start(self) -> gf.Port:
        return self.spine.start

    @property
    def end(self) -> gf.Port:
        return self.spine.end

    @property
    def length(self) -> float:
        """The spine's polyline length, in microns."""
        return self.spine.length

    @property
    def uniform(self) -> bool:
        return self.spine.uniform

    def to_dict(self) -> dict[str, object]:
        return self.spine.to_dict()

    @property
    def backbone(self) -> NDArray[np.float64]:
        """The spine's points, as gdsfactory9's `route.backbone`."""
        return self.points

    @property
    def start_port(self) -> gf.Port:
        return self.start

    @property
    def end_port(self) -> gf.Port:
        return self.end

    @property
    def route_length(self) -> float:
        """The length gdsfactory9's route reports as `route.length`.

        A manhattan route's is in database units, as kfactory's
        `get_length_from_area` (its default `length_function`): the sum of each
        placed cell's merged layer area over the route's width — which
        double-counts the overlap where two cells meet, so a bend contributes
        its arc *and* its square ends.

        An explicit `_length` (an all-angle or Dubins route, µm) wins; with no
        placed cells the spine stands in."""
        if self._length is not None:
            return float(self._length)
        if self.instances:
            if self.layer is not None and self.width:
                return (
                    1000.0
                    * sum(
                        float(instance.cell.area(self.layer))
                        for instance in self.instances
                    )
                    / float(self.width)
                )
            return 1000.0 * float(
                sum(
                    instance.cell.info["length"]
                    for instance in self.instances
                    if "length" in instance.cell.info
                )
            )
        return 1000.0 * self.length

    def __array__(
        self, dtype: np.typing.DTypeLike | None = None, copy: bool | None = None
    ) -> np.ndarray:
        return np.asarray(self.points, dtype=dtype)


def _route(
    port1: gf.Port | SimpleNamespace,
    port2: gf.Port | SimpleNamespace,
    points: np.ndarray | Sequence[tuple[float, float]],
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    *,
    instances: tuple[gf.Instance, ...] = (),
    n_bend90: int = 0,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    _length: float | None = None,
) -> Route:
    """The `Route` of one routed pair: its port-ended spine
    with what was placed on it."""
    return Route(
        _spine_between(port1, port2, points, cross_section),
        instances=instances,
        n_bend90=n_bend90,
        _length=_length,
        layer=layer,
        width=width,
    )


def _is_port(value: object) -> TypeGuard[gf.Port]:
    return hasattr(value, "x") and hasattr(value, "y")


def _is_coordinate(value: object) -> TypeGuard[tuple[float, ...]]:
    return (
        isinstance(value, tuple)
        and len(value) in (2, 3)
        and all(isinstance(item, (int, float)) for item in value)
    )


def _as_list(
    value: gf.Port | Ports | Sequence[gf.Port | Pin] | tuple[float, ...],
) -> list[gf.Port | Pin | tuple[float, ...]]:
    if _is_port(value) or _is_coordinate(value):
        return [value]
    return list(cast("Sequence[gf.Port | Pin]", value))


def _pairs(
    ports1: Port | Ports | list[Pin] | list[gf.Port] | Sequence[tuple[Port, Port]],
    ports2: Port | Ports | list[Pin] | list[gf.Port] | None,
) -> list[tuple]:
    if ports2 is None:
        # Single-argument form: the iterable contains pairs, not two banks.
        return [(a, b) for a, b in cast("Sequence[tuple[Port, Port]]", ports1)]
    first = _as_list(cast("Port | Ports | list[Pin] | list[gf.Port]", ports1))
    second = _as_list(ports2)
    return list(zip(first, second))


def _boxes(
    bboxes: Sequence[
        gt.BoundingBox | Bounds | _Box | tuple[tuple[float, float], tuple[float, float]]
    ]
    | None,
) -> list[_Box]:
    """Obstacle boxes in µm (a `Bounds`, `((x0, y0), (x1, y1))` or
    `(x0, y0, x1, y1)`) as the planner's dbu boxes."""

    boxes = []
    for box in bboxes or ():
        if isinstance(box, _Box):
            boxes.append(box)
            continue
        if (
            hasattr(box, "left")
            and hasattr(box, "right")
            and hasattr(box, "bottom")
            and hasattr(box, "top")
        ):
            box = (box.left, box.bottom, box.right, box.top)
        flat = np.asarray(box, dtype=np.float64).ravel()
        if flat.shape != (4,):
            raise ValueError(
                f"bbox {box!r} is not (x0, y0, x1, y1) or ((x0, y0), (x1, y1))"
            )
        boxes.append(
            _Box((_dbu(flat[0]), _dbu(flat[1])), (_dbu(flat[2]), _dbu(flat[3])))
        )
    return boxes


def _angled(
    ports: list[gf.Port], angles: float | Sequence[float] | None, name: str
) -> list:
    """Each port's transform, its exit direction overridden by `angles` (a
    single angle for every port, or one per port), as kfactory's
    `start_angles`/`end_angles`."""
    from ._trans import _Trans

    trans = [_trans_of(port) for port in ports]
    if angles is None:
        return trans
    if isinstance(angles, (int, float)):
        angles = [angles] * len(trans)
    angles = list(angles)
    if len(angles) != len(trans):
        raise ValueError(f"{name} has {len(angles)} values for {len(trans)} ports")
    return [
        _Trans(t.x, t.y, round(float(angle) / 90.0)) for t, angle in zip(trans, angles)
    ]


def _with_angle(
    port: gf.Port | SimpleNamespace, angle: float | None
) -> gf.Port | SimpleNamespace:
    """`port` leaving at `angle` (unchanged when None), keeping its centre and
    width for the lane planner."""

    if angle is None:
        return port
    x, y = float(port.center[0]), float(port.center[1])
    return SimpleNamespace(
        x=x,
        y=y,
        center=(x, y),
        angle=float(angle),
        orientation=float(angle),
        width=getattr(port, "width", 0.0),
    )


def _anchor(port: gf.Port | tuple[float, float, float]) -> gf.Port | SimpleNamespace:
    """An `(x, y, angle)` end as a port-like value with a `center`, so the
    waypoint and steps paths read it like a `Port`."""
    if hasattr(port, "center") or hasattr(port, "ports"):
        return port

    x, y, angle = (float(v) for v in port)
    return SimpleNamespace(x=x, y=y, center=(x, y), angle=angle, orientation=angle)


def _join_ends(
    given: np.ndarray,
    port1: gf.Port | SimpleNamespace,
    port2: gf.Port | SimpleNamespace,
    radius: float,
) -> np.ndarray:
    """One pair's spine through `given` waypoints, taken literally.

    A port whose leg to its nearest waypoint is axis-aligned joins it
    directly. One whose leg would run diagonally joins through
    `route_manhattan` instead, arriving along the first leg of the waypoints
    and leaving along their last (kfactory bends its way onto the first and
    off the last waypoint), so the join turns with room for the bend and
    never doubles back over the waypoints. A single waypoint has no leg: it
    is crossed along the axis of its larger offset from `port1`.
    """
    from .route_manhattan import route_manhattan

    points = [np.asarray(point, dtype=np.float64) for point in given]
    ends = [np.asarray(port.center, dtype=np.float64) for port in (port1, port2)]

    def diagonal(
        a: tuple[float, float] | np.ndarray, b: tuple[float, float] | np.ndarray
    ) -> bool:
        return abs(a[0] - b[0]) > 1e-9 and abs(a[1] - b[1]) > 1e-9

    def heading(vector: np.ndarray) -> float:
        return float(np.degrees(np.arctan2(vector[1], vector[0]))) % 360

    if len(points) > 1:
        arrive, leave = points[1] - points[0], points[-1] - points[-2]
    else:
        offset = points[0] - ends[0]
        axis = (
            np.array([np.sign(offset[0]), 0.0])
            if abs(offset[0]) >= abs(offset[1])
            else np.array([0.0, np.sign(offset[1])])
        )
        arrive = leave = axis
    head = (
        route_manhattan(port1, (*points[0], heading(-arrive)), radius)[:-1]
        if diagonal(ends[0], points[0])
        else [ends[0]]
    )
    tail = (
        route_manhattan((*points[-1], heading(leave)), port2, radius)[1:]
        if diagonal(points[-1], ends[1])
        else [ends[1]]
    )
    return np.vstack([*head, *points, *tail])


def _per_port(angles: float | Sequence[float] | None, count: int) -> list:
    if angles is None or isinstance(angles, (int, float)):
        return [angles] * count
    return list(angles)


def _steps_waypoints(
    steps: Sequence[dict[str, float]] | None,
    waypoints: Sequence[tuple[float, float]] | None,
    first: gf.Port | SimpleNamespace,
    last: gf.Port | SimpleNamespace,
) -> Sequence[tuple[float, float]] | None:
    """gdsfactory9's `steps` lowered to `waypoints`.

    Each step is a dict of `x`, `y`, `dx`, `dy`, starting from the first start
    port's centre: `x`/`y` set a coordinate, `dx`/`dy` move it. A single step
    is widened into two corner points a third and two thirds of the way along,
    as gdsfactory9 does, so it still makes a corridor.
    """
    from gdsfactory.typings import STEP_DIRECTIVES

    if not steps:
        return waypoints
    if waypoints is not None:
        raise ValueError("Provide only one of steps or waypoints")
    x, y = float(first.center[0]), float(first.center[1])
    points = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError(
                f"Invalid step {step!r}. Each step must be a dict with keys (x, y, dx, dy)."
            )
        unknown = set(step) - STEP_DIRECTIVES
        if unknown:
            raise ValueError(
                f"Invalid step directives: {sorted(unknown)}. "
                f"Valid directives are {sorted(STEP_DIRECTIVES)}"
            )
        x = step.get("x", x) + step.get("dx", 0)
        y = step.get("y", y) + step.get("dy", 0)
        points.append((float(x), float(y)))
    if len(points) == 1:
        x1, y1 = float(first.center[0]), float(first.center[1])
        x2, y2 = float(last.center[0]), float(last.center[1])
        orientation = round(float(last.orientation)) % 360
        if orientation in (0, 180):
            points = [(x, y1 + (y2 - y1) / 3), (x, y1 + 2 * (y2 - y1) / 3)]
        else:
            points = [(x1 + (x2 - x1) / 3, y), (x1 + 2 * (x2 - x1) / 3, y)]
    return points


def _check_markers(show_waypoints: bool, layer_marker: gt.LayerSpec | None) -> None:
    """gdsfactory10 has no global marker layer, so `show_waypoints`
    needs an explicit `layer_marker`."""
    if show_waypoints and layer_marker is None:
        raise ValueError(
            "show_waypoints needs layer_marker: gdsfactory10 has no global marker layer"
        )


def _place_markers(
    component: gf.Component,
    waypoints: Sequence[tuple[float, float]] | None,
    layer_marker: gt.LayerSpec | None,
) -> None:
    """A 10 µm square on `layer_marker` at each waypoint, as gdsfactory9's
    `show_waypoints`/`layer_marker`, placed once the routes are."""
    if waypoints is None or layer_marker is None:
        return
    for x, y in waypoints:
        marker = component << gf.components.rectangle(
            size=(10, 10), layer=layer_marker, centered=True, port_type=None
        )
        marker.move((float(x), float(y)))


def _label_lengths(
    component: gf.Component, routes: Sequence[Route], layer_label: gt.LayerSpec | None
) -> None:
    """Each route's length as a label, as gdsfactory9's `layer_label`: the
    length in µm to three decimals (gdsfactory9 after 9.51.0; 9.51.0 wrote
    dbu), at the centre of the route's first instance (its start when it
    places none)."""
    if layer_label is None:
        return
    for route in routes:
        instances = getattr(route, "instances", None)
        position = (
            tuple(map(float, instances[0].dcenter))
            if instances
            else (float(route.points[0][0]), float(route.points[0][1]))
        )
        component.add_label(
            text=f"{route.route_length * 0.001:.3f}",
            position=position,
            layer=layer_label,
        )


@dataclass(eq=False)
class _PlannedBundle:
    """The planning half of `route_bundle`, shared with `gf.routing.plan`."""

    planned: list[
        tuple[
            gf.Port | SimpleNamespace,
            gf.Port | SimpleNamespace,
            np.ndarray,
        ]
    ]
    bundle: list[Spine]
    waypoints: Coordinates | None
    cross_section: CrossSectionSpec | None
    resolved: (
        gt.ComponentSpecOrComponent
        | tuple[gt.ComponentSpecOrComponent, gt.ComponentSpecOrComponent]
        | None
    )
    run: gt.ComponentSpecOrComponent | None
    radius: float


def _plan_bundle(
    ports1: Port | Ports | list[Pin] | list[Port] | None = None,
    ports2: Port | Ports | list[Pin] | list[Port] | None = None,
    *,
    config: dict[str, object] | None = None,
    bend: ComponentSpec | None = None,
    straight: ComponentSpec | None = None,
    cross_section: CrossSectionSpec | None = None,
    radius: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    separation: float = 3.0,
    bboxes: Sequence[BoundingBox] | None = (),
    sort_ports: bool = False,
    waypoints: Coordinates | Sequence[Coordinate] | None = None,
    steps: Sequence[dict[str, float]] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
) -> _PlannedBundle:
    """Compute a bundle's port-ended spines without placing any geometry."""
    from ._trans import _dbu, _um

    if ports1 is None:
        raise TypeError(
            "route_bundle() missing 1 required positional argument: 'ports1'"
        )

    pairs = _pairs(ports1, ports2)

    def _is_pin(end: gf.Port) -> bool:
        return hasattr(end, "ports") and not hasattr(end, "x")

    # gdsfactory rejects mixing Pins and Ports.
    for first, second in pairs:
        if _is_pin(first) != _is_pin(second):
            raise TypeError("route_bundle cannot mix Pins and Ports")
    # A pin (a named group of ports) resolves to its closest port pair.
    if any(_is_pin(end) for pair in pairs for end in pair):
        from .resolve_pins import resolve_pin_pair

        pairs = [resolve_pin_pair(a, b) for a, b in pairs]
    pairs = [(_anchor(a), _anchor(b)) for a, b in pairs]
    if isinstance(cross_section, str):
        cross_section = gf.get_cross_section(cross_section)
    if radius is None:
        fixed = _bend_radius(bend)
        if cross_section is None and fixed is None:
            # All lanes share one floorplan; reserve enough room for each.
            radius = max(
                _default_radius(getattr(port, "cross_section", None))
                for port, _ in pairs
            )
        else:
            radius = _default_radius(cross_section, fixed)
    planning_radius = radius
    resolved, run = bend, straight
    if config is None:
        from .route_single import _corner_reserve, _default_cells, _require_bend_radius

        resolved, run = _default_cells(cross_section, radius, bend, straight)
        _require_bend_radius(cross_section, radius, resolved)
        # The reserve depends only on the bend and the port's domain, so
        # measure one sample per domain rather than once per port.
        samples = {getattr(port, "domain", None): port for port, _ in pairs}
        planning_radius = max(
            _corner_reserve(port, resolved, radius) for port in samples.values()
        )
    waypoints = _steps_waypoints(steps, waypoints, pairs[0][0], pairs[0][1])
    _check_markers(show_waypoints, layer_marker)
    routers = route_smart(
        _angled([port1 for port1, _ in pairs], start_angles, "start_angles"),
        _angled([port2 for _, port2 in pairs], end_angles, "end_angles"),
        widths=[_dbu(getattr(port1, "width", 0.0)) for port1, _ in pairs],
        bend90_radius=_dbu(planning_radius),
        separation=_dbu(separation),
        starts=[_dbu(start_straight_length)] * len(pairs),
        ends=[_dbu(end_straight_length)] * len(pairs),
        bboxes=_boxes(bboxes),
        sort_ports=sort_ports,
    )
    # A caller's `waypoints` is the corridor each route follows (gdsfactory's
    # `waypoints`), the route still starting and ending at its ports; without one
    # the planner's spine is what the route follows.
    given = None if waypoints is None else np.asarray(waypoints, dtype=np.float64)
    corridors = (
        _waypoint_lanes(
            [
                (_with_angle(a, sa), _with_angle(b, ea))
                for (a, b), sa, ea in zip(
                    pairs,
                    _per_port(start_angles, len(pairs)),
                    _per_port(end_angles, len(pairs)),
                )
            ],
            given,
            separation,
            planning_radius,
            sort_ports=sort_ports,
        )
        if given is not None and len(pairs) > 1
        else None
    )
    planned = (
        []
        if corridors is None
        else [(pairs[i][0], pairs[j][1], spine) for i, j, spine in corridors]
    )
    for index, router in enumerate([] if corridors is not None else routers):
        if given is not None:
            endpoint1, endpoint2 = pairs[index]
        else:
            endpoint1 = pairs[router.start_index][0]
            endpoint2 = pairs[router.end_index][1]
        spine = (
            _join_ends(
                given,
                _with_angle(endpoint1, _per_port(start_angles, len(pairs))[index]),
                _with_angle(endpoint2, _per_port(end_angles, len(pairs))[index]),
                planning_radius,
            )
            if given is not None
            else np.asarray(
                [(_um(x), _um(y)) for x, y in router.start.pts], dtype=np.float64
            )
        )
        planned.append((endpoint1, endpoint2, spine))
    bundle = [
        _spine_between(
            endpoint1,
            endpoint2,
            _without_collinear(spine),
            cross_section,
            check_start=start_angles is None,
            check_end=end_angles is None,
        )
        for endpoint1, endpoint2, spine in planned
    ]
    return _PlannedBundle(
        planned=planned,
        bundle=bundle,
        waypoints=waypoints,
        cross_section=cross_section,
        resolved=resolved,
        run=run,
        radius=radius,
    )


@mirrors(
    "gdsfactory.routing.route_bundle",
    alternative={
        "layer": "cross_section",
        "port1": "ports1",
        "port2": "ports2",
        "route_width": "cross_section",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port_type": "a route's port type is its cross-section's domain",
        "raise_on_error": "gdsfactory10 routes place or raise \u2014 there is no error policy",
        "router": "use route_bundle_electrical for the electrical model",
        "auto_taper_taper": "deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
    },
    pending=(
        "auto_taper",
        "min_straight_taper",
        "path_length_matching_config",
        "sbend",
        "taper",
    ),
    type_divergence={
        "bboxes": "gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box",
        "return": "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]",
        "waypoints": "gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point",
    },
    adds=("config",),
)
def route_bundle(
    component: Component,
    ports1: Port | Ports | list[Pin] | list[Port] | None = None,
    ports2: Port | Ports | list[Pin] | list[Port] | None = None,
    *,
    config: Annotated[dict[str, object] | None, MirrorAdded] = None,
    bend: ComponentSpec | None = None,
    straight: ComponentSpec | None = None,
    cross_section: CrossSectionSpec | None = None,
    radius: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    separation: float = 3.0,
    bboxes: Annotated[
        Sequence[BoundingBox] | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box"
        ),
    ] = (),
    sort_ports: bool = False,
    layer_label: LayerSpec | None = None,
    port1: Annotated[Port | None, MirrorAlternative("ports1")] = None,
    port2: Annotated[Port | None, MirrorAlternative("ports2")] = None,
    waypoints: Annotated[
        Coordinates | Sequence[Coordinate] | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point"
        ),
    ] = None,
    steps: Sequence[dict[str, float]] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
) -> Annotated[
    list[Route],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]"
    ),
]:
    """Route a bundle of port pairs, as `gf.routing.route_bundle`.

    `ports1`/`ports2` are two sequences of ports, or (with `ports2=None`)
    `ports1` is a sequence of `(start, end)` pairs. The pairs are one
    `route_smart` bundle, each materialized through `route_single`. An optical
    route whose first or last leg leaves its port more than 0.001 radians off
    the port orientation raises `ValueError`; `start_angles` skips the start
    check and `end_angles` the end check. Returns the spines.

    Args:
        component: component to add the routes to.
        ports1: starting port or list of starting ports.
        ports2: end port or list of end ports.
        config: [adds] Optional gdsfactory10 route materializer configuration.
        bend: function for the bend. Defaults to euler.
        straight: function for the straight. Defaults to straight.
        cross_section: CrossSection or function that returns a cross_section. Required unless both layer and route_width are given. Mutually exclusive with layer.
        radius: bend radius in um. If None, use a pre-built bend's radius or
            10 um raised to the cross-section's minimum if necessary.
        start_straight_length: minimum straight length in um after the start ports.
        end_straight_length: minimum straight length in um before the end ports.
        separation: bundle separation (center to center) in um.
        bboxes: [type_divergence: gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box] list of bounding boxes to avoid collisions.
        sort_ports: sort port coordinates.
        layer_label: layer to place length labels on the route.
        port1: [alternative -> ports1] deprecated, use ports1. Single start port for single-port routing.
        port2: [alternative -> ports2] deprecated, use ports2. Single end port for single-port routing.
        waypoints: [type_divergence: gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point] list of waypoints to add to the route.
        steps: list of steps to add to the route, each a dict of `x`, `y`, `dx`, `dy`. Mutually exclusive with waypoints.
        start_angles: overrides the orientation of the start ports: one value for every port, or one per port.
        end_angles: overrides the orientation of the end ports: one value for every port, or one per port.
        show_waypoints: if True, places markers at each waypoint or step. gdsfactory10 has no global marker layer, so it needs layer_marker.
        layer_marker: layer for the waypoint and step markers. Setting it places markers even when show_waypoints=False.

    gdsfactory9 Args:
        layer: [alternative -> cross_section] Use `cross_section` instead (layer to use for the route. Requires route_width. Mutually exclusive with cross_section.).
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
        port_type: [removed] a route's port type is its cross-section's domain.
        raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
        router: [removed] use route_bundle_electrical for the electrical model.
        auto_taper: [pending] port-width tapers are picked from layer_transitions, which gdsfactory10 does not model; place a taper on the port before routing.
        min_straight_taper: [pending] only meaningful with taper.
        path_length_matching_config: [pending] the bundle planner has no path-length-matching pass yet.
        sbend: [pending] the bundle planner has no S-bend fallback for ports offset by less than two bend radii.
        taper: [pending] long straights are not widened: the materializer places one straight per leg.

    Returns:
        [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `list[Spine]`.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.Component()
        a = c << gf.components.mmi1x2()
        b = c << gf.components.mmi1x2()
        b.move((60, 20))
        b.mirror()
        gf.routing.route_bundle(c, [a.ports["o2"], a.ports["o3"]], [b.ports["o2"], b.ports["o3"]], sort_ports=True)
        c.plot()
        ```
    """
    import warnings

    # gdsfactory's single-pair spelling, kept as a deprecated alias.
    if port1 is not None or port2 is not None:
        warnings.warn(
            "route_bundle(port1=, port2=) is deprecated; use ports1=, ports2=",
            stacklevel=2,
        )
        if ports1 is None and port1 is not None:
            ports1 = [port1]
        ports2 = (
            ports2 if ports2 is not None else ([port2] if port2 is not None else None)
        )
    if ports1 is None:
        raise TypeError(
            "route_bundle() missing 1 required positional argument: 'ports1'"
        )

    result = _plan_bundle(
        ports1,
        ports2,
        config=config,
        bend=bend,
        straight=straight,
        cross_section=cross_section,
        radius=radius,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        separation=separation,
        bboxes=bboxes,
        sort_ports=sort_ports,
        waypoints=waypoints,
        steps=steps,
        start_angles=start_angles,
        end_angles=end_angles,
        show_waypoints=show_waypoints,
        layer_marker=layer_marker,
    )
    bundle = result.bundle
    if config is None:
        from gdsfactory._materializers import _place_run

        from .route_single import _plan_builtin

        assert result.run is not None and result.resolved is not None
        # Validate every lane before committing the first placement.
        plans = _plan_builtin(
            bundle,
            result.run,
            result.resolved,
            result.radius,
            result.cross_section,
        )
        placements = [
            _place_run(component, one, pieces)
            for one, pieces in zip(bundle, plans, strict=True)
        ]
    else:
        from gdsfactory._routes import _on_spine

        before = len(list(component.insts))
        gf.route(component, bundle, config)
        placed = list(component.insts)[before:]
        placements = [
            [inst for inst, _ in _on_spine(placed, one.points)] for one in bundle
        ]
    spines: list[Route] = []
    for (endpoint1, endpoint2, spine), placed in zip(
        result.planned, placements, strict=True
    ):
        spines.append(
            _route(
                endpoint1,
                endpoint2,
                spine,
                result.cross_section,
                instances=tuple(placed),
                layer=getattr(endpoint1, "layer", None),
                width=getattr(endpoint1, "width", None),
                n_bend90=sum(1 for instance in placed if "bend" in instance.cell.name),
            )
        )
    _label_lengths(component, spines, layer_label)
    _place_markers(component, result.waypoints, layer_marker)
    return spines


class _BundlePlan(TypedDict):
    widths: list[int]
    bend90_radius: int
    separation: int
    starts: list[int]
    ends: list[int]


def _waypoint_lanes(
    pairs: Sequence[tuple[gf.Port | SimpleNamespace, gf.Port | SimpleNamespace]],
    waypoints: np.ndarray,
    separation: float,
    radius: float,
    width: float | None = None,
    sort_ports: bool = False,
) -> list[tuple[int, int, np.ndarray]]:
    """One `(start index, end index, spine)` per pair through a shared
    `waypoints` corridor, each in its own lane (kfactory's `_route_waypoints`).

    The lanes run parallel to the corridor at a pitch of the port width plus
    `separation`, centred on it. A `width` (an electrical wire's) replaces the
    port widths in the pitch. As kfactory, the start ports fan in to the
    lanes as one sorted `route_smart` bundle, arriving along the lane's first
    leg at its first corner, and the end ports fan out from them as another,
    leaving along the last leg from its last corner: each fan is planned as a
    bundle, so its joins nest instead of crossing, and a lane end a port
    cannot reach in line is not forced into a loop. With `sort_ports` the end
    ports take the lanes in their own sorted order (the pairs are re-matched,
    as `route_smart` re-matches them); without it each end port follows its
    pair's start port into that lane.
    """
    from .route_bundle_all_angle import _lane_offsets, _left, _offset_polyline

    corridor = [waypoints[0]]
    for point in waypoints[1:]:
        if np.hypot(*(point - corridor[-1])) > 1e-9:
            corridor.append(point)
    if len(corridor) < 2:
        raise ValueError("waypoints must hold at least two distinct points")
    first = corridor[1] - corridor[0]
    along = first / np.hypot(*first)
    left = _left(along)

    def rank(i: int) -> tuple[float, float]:
        center = np.asarray(pairs[i][0].center, dtype=float)
        return (-round(float(np.dot(center, left)), 3), -float(np.dot(center, along)))

    # The lane pitch follows the start ports, leftmost lane first.
    widths = [
        float(width if width is not None else getattr(pairs[i][0], "width", 0.0) or 0.0)
        for i in sorted(range(len(pairs)), key=rank)
    ]
    offsets = _lane_offsets(widths, [separation] * len(pairs))
    lanes = [_offset_polyline(corridor, offset) for offset in offsets]
    middles = [lane[1:-1] if len(lane) > 2 else [lane[1]] for lane in lanes]

    def heading(vector: np.ndarray) -> float:
        return float(np.degrees(np.arctan2(vector[1], vector[0]))) % 360

    heads = [
        (middle[0][0], middle[0][1], heading(lane[0] - lane[1]))
        for lane, middle in zip(lanes, middles)
    ]
    tails = [
        (middle[-1][0], middle[-1][1], heading(lane[-1] - lane[-2]))
        for lane, middle in zip(lanes, middles)
    ]
    count = len(pairs)
    plan: _BundlePlan = dict(
        widths=[_dbu(w) for w in widths],
        bend90_radius=_dbu(radius),
        separation=_dbu(separation),
        starts=[0] * count,
        ends=[0] * count,
    )
    fan_in = route_smart([a for a, _ in pairs], heads, sort_ports=True, **plan)
    start_of = {router.end_index: router for router in fan_in}
    if sort_ports:
        fan_out = route_smart([b for _, b in pairs], tails, sort_ports=True, **plan)
        end_of = {router.end_index: router for router in fan_out}
        ends = {lane: end_of[lane].start_index for lane in range(count)}
    else:
        ends = {lane: start_of[lane].start_index for lane in range(count)}
        fan_out = route_smart(
            [pairs[ends[lane]][1] for lane in range(count)],
            tails,
            sort_ports=False,
            **plan,
        )
        end_of = {router.end_index: router for router in fan_out}

    def um(router: _Router) -> list[tuple[float, float]]:
        return [(_um(x), _um(y)) for x, y in router.start.pts]

    planned = []
    for lane in range(count):
        head = um(start_of[lane])
        tail = um(end_of[lane])[::-1]
        planned.append(
            (
                start_of[lane].start_index,
                ends[lane],
                np.vstack([head[:-1], *middles[lane], tail[1:]]).astype(np.float64),
            )
        )
    # In the callers' order, as before the fans were planned as bundles.
    return sorted(planned, key=lambda one: one[0])


def route_bundle_from_waypoints(
    component: gf.Component,
    ports1: list[gf.Port],
    ports2: list[gf.Port] | None = None,
    *,
    waypoints: Sequence[tuple[float, float]] | None = None,
    config: dict[str, object] | None = None,
    bend: gt.ComponentSpecOrComponent | None = None,
    straight: gt.ComponentSpecOrComponent | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    radius: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    separation: float = 3.0,
    bboxes: Sequence[gt.BoundingBox] | None = (),
    sort_ports: bool = False,
    layer_label: gt.LayerSpec | None = None,
    port1: gf.Port | None = None,
    port2: gf.Port | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    show_waypoints: bool = False,
    layer_marker: gt.LayerSpec | None = None,
) -> list[Route]:
    """A bundle routed through an explicit corridor.

    The strategy a `.pic.yml` names when its routes carry `waypoints` (gdsfactory10's
    own name: gdsfactory9 has no such entry point — it passes `waypoints` to its
    `route_bundle`), so the corridor travels the same way. Its parameters are
    `route_bundle`'s, named rather than a `**kwargs` pass-through.

    """

    return route_bundle(
        component,
        ports1,
        ports2,
        waypoints=waypoints,
        config=config,
        bend=bend,
        straight=straight,
        cross_section=cross_section,
        radius=radius,
        start_straight_length=start_straight_length,
        end_straight_length=end_straight_length,
        separation=separation,
        bboxes=bboxes,
        sort_ports=sort_ports,
        layer_label=layer_label,
        port1=port1,
        port2=port2,
        start_angles=start_angles,
        end_angles=end_angles,
        show_waypoints=show_waypoints,
        layer_marker=layer_marker,
    )


@mirrors(
    "gdsfactory.routing.route_bundle_electrical",
    alternative={
        "auto_taper_taper": "taper",
        "layer": "cross_section",
        "port1": "ports1",
        "port2": "ports2",
    },
    removed={
        "allow_layer_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce layer matching",
        "allow_type_mismatch": "a route's port type is its cross-section's domain",
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching",
        "bend": "gdsfactory10's electrical route is a mitered polygon \u2014 it places no bend cells",
        "collision_check_layers": "gdsfactory10 routes do not collision-check",
        "constraints": "kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "min_straight_taper": "gdsfactory10's electrical route is one polygon: it has no long straights to taper",
        "name": "only names kfactory constraints, which gdsfactory10 does not have",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port_type": "a route's port type is its cross-section's domain",
        "radius": "gdsfactory10's electrical route is a straight mitered wire with no bend radius",
        "raise_on_error": "gdsfactory10 routes place or raise \u2014 there is no error policy",
        "router": "route_bundle_electrical is already the electrical model",
        "sbend": "a wire with zero bend radius never needs an S-bend fallback",
        "straight": "gdsfactory10's electrical route is a mitered polygon \u2014 it places no straight cells",
    },
    pending=("path_length_matching_config",),
    type_divergence={
        "bboxes": "gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box",
        "return": "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]",
        "waypoints": "gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point",
    },
    adds=("width",),
)
def route_bundle_electrical(
    component: Component,
    ports1: Port | Ports | list[Pin] | list[Port] | None,
    ports2: Port | Ports | list[Pin] | list[Port] | None = None,
    *,
    layer: Annotated[LayerSpec | None, MirrorAlternative("cross_section")] = None,
    width: Annotated[float | None, MirrorAdded] = None,
    route_width: float | None = None,
    cross_section: CrossSectionSpec | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    separation: float = 3.0,
    sort_ports: bool = False,
    auto_taper: bool = False,
    taper: ComponentSpec | None = None,
    bboxes: Annotated[
        Sequence[BoundingBox] | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box"
        ),
    ] = (),
    waypoints: Annotated[
        Coordinates | Sequence[Coordinate] | None,
        MirrorTypeDivergence(
            "gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point"
        ),
    ] = None,
    steps: Sequence[dict[str, float]] | None = None,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    layer_label: LayerSpec | None = None,
    show_waypoints: bool = False,
    layer_marker: LayerSpec | None = None,
) -> Annotated[
    list[Route],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]"
    ),
]:
    """Route a bundle of electrical port pairs, as `gf.routing.route_bundle_electrical`.

    The pairs are one `route_smart` bundle (bend radius 0), each a mitered metal
    polygon. `width`/`route_width` is the wire width and `layer` a resolved
    `(layer, datatype)` pair; a `cross_section` supplies the layer, and the
    width unless `width`/`route_width` overrides it. With
    `auto_taper`, a `taper` spec adds a width taper on each port whose width
    differs from the profile's.

    Args:
        component: component to add the routes to.
        ports1: starting port or list of starting ports.
        ports2: end port or list of end ports.
        layer: [alternative -> cross_section] layer to use for the route. Requires route_width. Mutually exclusive with cross_section.
        width: [adds] Main waveguide or strip width in um.
        route_width: width of the route. If None, defaults to cross_section.width.
        cross_section: CrossSection or function that returns a cross_section. Required unless both layer and route_width are given. Mutually exclusive with layer.
        start_straight_length: minimum straight length in um after the start ports.
        end_straight_length: minimum straight length in um before the end ports.
        separation: bundle separation (center to center) in um.
        sort_ports: sort port coordinates.
        auto_taper: if True, auto-tapers ports to the cross-section of the route.
        taper: with auto_taper, the taper placed on each port whose width differs from the route's.
        bboxes: [type_divergence: gdsfactory10 uses BoundingBox tuples instead of gdsfactory9's kdb.DBox/Box] list of bounding boxes to avoid collisions.
        waypoints: [type_divergence: gdsfactory10 uses Coordinate tuples instead of gdsfactory9's kdb.DPoint/Point] list of waypoints to add to the route.
        steps: list of steps to add to the route, each a dict of `x`, `y`, `dx`, `dy`. Mutually exclusive with waypoints.
        start_angles: overrides the orientation of the start ports: one value for every port, or one per port.
        end_angles: overrides the orientation of the end ports: one value for every port, or one per port.
        layer_label: layer to place length labels on the route.
        show_waypoints: if True, places markers at each waypoint or step. gdsfactory10 has no global marker layer, so it needs layer_marker.
        layer_marker: layer for the waypoint and step markers. Setting it places markers even when show_waypoints=False.

    gdsfactory9 Args:
        auto_taper_taper: [alternative -> taper] Use `taper` instead (deprecated, use layer_transitions instead. When set together with auto_taper=True this taper is used and layer_transitions is ignored.).
        port1: [alternative -> ports1] Use `ports1` instead (deprecated, use ports1. Single start port for single-port routing.).
        port2: [alternative -> ports2] Use `ports2` instead (deprecated, use ports2. Single end port for single-port routing.).
        allow_layer_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce layer matching.
        allow_type_mismatch: [removed] a route's port type is its cross-section's domain.
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching.
        bend: [removed] gdsfactory10's electrical route is a mitered polygon — it places no bend cells.
        collision_check_layers: [removed] gdsfactory10 routes do not collision-check.
        constraints: [removed] kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        min_straight_taper: [removed] gdsfactory10's electrical route is one polygon: it has no long straights to taper.
        name: [removed] only names kfactory constraints, which gdsfactory10 does not have.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port_type: [removed] a route's port type is its cross-section's domain.
        radius: [removed] gdsfactory10's electrical route is a straight mitered wire with no bend radius.
        raise_on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
        router: [removed] route_bundle_electrical is already the electrical model.
        sbend: [removed] a wire with zero bend radius never needs an S-bend fallback.
        straight: [removed] gdsfactory10's electrical route is a mitered polygon — it places no straight cells.
        path_length_matching_config: [pending] the bundle planner has no path-length-matching pass yet.

    Returns:
        [type_divergence: gdsfactory10 returns list[Spine] routes (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's list[ManhattanRoute]] Result of type `list[Spine]`.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.Component()
        p1 = c << gf.components.pad_array(columns=2)
        p2 = c << gf.components.pad_array(columns=2)
        p2.move((0, 250))
        gf.routing.route_bundle_electrical(c, [p1.ports["e11"], p1.ports["e12"]], [p2.ports["e11"], p2.ports["e12"]], width=10, layer=(49, 0))
        c.plot()
        ```
    """
    import gdsfactory as gf

    pairs = _pairs(ports1, ports2)
    if cross_section is not None:
        # A spec may be a name, a dict, a factory or a profile.
        cross_section = gf.get_cross_section(cross_section)
        layer = cross_section.layer
        if width is None and route_width is None:
            width = cross_section.width
    # As gdsfactory's `get_cross_section(cross_section, width=route_width)`:
    # a given width overrides the cross-section's.
    line_width = width if width is not None else route_width

    def taped(port: gf.Port) -> gf.Port:
        if not auto_taper or taper is None:
            return port
        port_width = getattr(port, "width", None)
        if port_width is None or abs(float(port_width) - float(line_width)) < 1e-9:
            return port
        # On the `layer` path there is no cross-section: the taper takes the
        # route's layer instead.
        profile = (
            {"cross_section": cross_section}
            if cross_section is not None
            else {"layer": layer}
        )
        ref = component << gf.get_component(
            taper,
            width1=line_width,
            width2=float(port_width),
            **profile,
            settings={"port_types": ("electrical", "electrical")}
            if taper == "taper"
            else None,
        )
        ref.connect("o2", port)
        return ref.ports["o1"]

    first = [taped(port1) for port1, _ in pairs]
    second = [taped(port2) for _, port2 in pairs]
    waypoints = _steps_waypoints(steps, waypoints, first[0], second[0])
    _check_markers(show_waypoints, layer_marker)
    if waypoints is None:
        routers = route_smart(
            _angled(first, start_angles, "start_angles"),
            _angled(second, end_angles, "end_angles"),
            widths=[_dbu(line_width)] * len(pairs),
            bend90_radius=0,
            separation=_dbu(separation),
            starts=[_dbu(start_straight_length)] * len(pairs),
            ends=[_dbu(end_straight_length)] * len(pairs),
            bboxes=_boxes(bboxes),
            sort_ports=sort_ports,
        )
        routed = [
            (
                first[router.start_index],
                second[router.end_index],
                np.asarray(
                    [(_um(x), _um(y)) for x, y in router.start.pts], dtype=np.float64
                ),
            )
            for router in routers
        ]
    else:
        # A caller's corridor, as the optical bundle's: one pair runs through
        # it, several each take a lane `separation` apart.
        given = np.asarray(waypoints, dtype=np.float64)
        if len(pairs) == 1:
            corridors = [
                (
                    0,
                    0,
                    np.vstack([first[0].center, given, second[0].center]).astype(
                        np.float64
                    ),
                )
            ]
        else:
            corridors = _waypoint_lanes(
                [
                    (_with_angle(a, sa), _with_angle(b, ea))
                    for a, b, sa, ea in zip(
                        first,
                        second,
                        _per_port(start_angles, len(pairs)),
                        _per_port(end_angles, len(pairs)),
                    )
                ],
                given,
                separation,
                0.0,
                width=line_width,
                sort_ports=sort_ports,
            )
        routed = [
            (first[i], second[j], _without_collinear(spine))
            for i, j, spine in corridors
        ]
    spines: list[Route] = []
    for start, end, spine in routed:
        spines.append(_route(start, end, spine, layer=layer, width=line_width))
        gf.extrude(component, gf.rect(layer, line_width), spine, ports=None)
    for start, end, _ in routed:
        component.record_route_connect(start, end)
    _label_lengths(component, spines, layer_label)
    _place_markers(component, waypoints, layer_marker)
    return spines


@mirrors("gdsfactory.routing.route_bundle.get_min_spacing")
def get_min_spacing(
    ports1: Ports,
    ports2: Ports,
    separation: float = 5.0,
    radius: float = 5.0,
    sort_ports: bool = True,
) -> float:
    """The vertical room a fanout needs, as gdsfactory9's `get_min_spacing`.

    Args:
        ports1: first list of ports.
        ports2: second list of ports.
        separation: minimum separation between two straights in um.
        radius: bend radius in um.
        sort_ports: sort the ports according to the axis.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.route_bundle import get_min_spacing

        a = gf.components.mmi1x2()
        get_min_spacing([a.ports["o2"], a.ports["o3"]], [a.ports["o2"], a.ports["o3"]])
        ```
    """
    ports1 = list(ports1)
    ports2 = list(ports2)
    if not ports1 or not ports2:
        raise ValueError("ports1 and ports2 must be non-empty")
    if len(ports1) != len(ports2):
        raise ValueError(f"ports1={len(ports1)} and ports2={len(ports2)} must be equal")
    axis = "X" if ports1[0].orientation in (0, 180) else "Y"
    if sort_ports and axis == "X":
        ports1 = sorted(ports1, key=lambda port: port.y)
        ports2 = sorted(ports2, key=lambda port: port.y)
    elif sort_ports:
        ports1 = sorted(ports1, key=lambda port: port.x)
        ports2 = sorted(ports2, key=lambda port: port.x)
    j = 0
    min_j = 0
    max_j = 0
    for port1, port2 in zip(ports1, ports2):
        a = port1.y if axis == "X" else port1.x
        b = port2.y if axis == "X" else port2.x
        j += 1 if b >= a else -1
        min_j = min(min_j, j)
        max_j = max(max_j, j)
    return (max_j - min_j) * separation + 2 * radius + 1.0


TOLERANCE = 1
"""Tolerance, in database units, for placing a route, as gdsfactory's."""

OpticalManhattanRoute = Route
"""A manhattan route; gdsfactory9 names kfactory's, gdsfactory10 the materialized geometry."""
