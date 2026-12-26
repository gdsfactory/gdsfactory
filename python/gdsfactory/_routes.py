"""Materializing a route's spine into geometry."""

from __future__ import annotations

import functools
import importlib
import importlib.machinery
import importlib.util
import inspect
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, NotRequired, TypedDict, cast

import numpy as np
import numpy.typing as npt

from gdsfactory import _gdsf
from gdsfactory._gdsf import Component, module_of
from gdsfactory._gdsf import snap as _snap
from gdsfactory._materializer import _resolve_materializer
from gdsfactory._resolve import _as_cross_section, _rehydrate
from gdsfactory._session import build

if TYPE_CHECKING:
    from typing_extensions import TypeIs

    import gdsfactory.typings as gt
    from gdsfactory._materializer import ConfiguredMaterializer, _Materializer
    from gdsfactory._materializers import Route, Spine
    from gdsfactory._planning import ErrorSpine


class _Function(TypedDict):
    name: str
    params: NotRequired[str]


class _Kind(TypedDict, total=False):
    function: _Function
    polygons: dict[str, object]


def _kind(config: Mapping[str, object]) -> _Kind:
    kind = config["kind"]
    if not isinstance(kind, dict):
        raise TypeError("materializer kind must be a mapping")
    if "function" in kind:
        spec = kind["function"]
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
            raise ValueError("a materializer function needs a name")
    return cast(_Kind, kind)


class _Frame(TypedDict):
    angle: float
    mirror: bool


if TYPE_CHECKING:
    _RouteSpec = TypedDict(
        "_RouteSpec",
        {
            "name": str,
            "config": Mapping[str, object],
            "points": Sequence[Sequence[float]],
            "from": NotRequired[gt.CrossSectionSpec],
            "to": NotRequired[gt.CrossSectionSpec],
            "frames": NotRequired[tuple[_Frame | None, _Frame | None]],
        },
    )


_Placement = tuple[str, tuple[float, float, float, bool]]


def _unit(vector: tuple[float, float]) -> tuple[int, int]:
    return (
        0 if vector[0] == 0 else (1 if vector[0] > 0 else -1),
        0 if vector[1] == 0 else (1 if vector[1] > 0 else -1),
    )


def _heading_angle(vector: tuple[int, int]) -> float:
    return {(1, 0): 0.0, (0, 1): 90.0, (-1, 0): 180.0, (0, -1): 270.0}[vector]


def _same_profile(from_: gt.CrossSectionSpec, to: gt.CrossSectionSpec) -> bool:
    """Whether the two route ends are the same section: equal by bands, so a
    `builtin.rect` and a named preset with the same section do not force a
    transition (their bend radii may differ). An end is a reference or a
    `CrossSection` (a declared materializer's `Spine` carries objects). A
    missing end skips the check."""
    if from_ is None or to is None:
        return True
    if from_ == to:
        return True
    try:
        a = _as_cross_section(from_)
        b = _as_cross_section(to)
    except Exception:
        return False
    return a.bands() == b.bands()


def _declared_radius(bend: Component) -> float | None:
    """The radius a built bend reports, else the one it was called with.

    A bend called with `radius=None` (the profile's radius, gdsfactory 9's
    convention) has no radius argument, but its `info["radius"]` says what it
    drew, as gdsfactory 9's bends record it. A square wire corner accepts
    radius for compatibility but ignores it.
    """
    if bend.function_name == "wire_corner":
        return None
    reported = dict(bend.info).get("radius")
    return reported if reported is not None else bend.settings.get("radius", None)


def _default_radius(
    cross_section: gt.CrossSectionSpec | None, fixed: float | None = None
) -> float:
    """Only a planner-chosen radius can grow to meet the profile minimum."""
    if fixed is not None:
        return fixed
    if cross_section is None:
        return 10.0
    return max(10.0, _as_cross_section(cross_section).radius_min)


def _parameters(factory: Callable[..., object]) -> tuple[str, ...] | None:
    try:
        return tuple(inspect.signature(factory).parameters)
    except (TypeError, ValueError):
        return None


_cached_parameters = functools.lru_cache(maxsize=256)(_parameters)


def _signature_parameters(factory: object) -> tuple[str, ...] | None:
    """Cache factory signatures, not route profiles or bound arguments."""
    if not callable(factory):
        return None
    # Keyword bindings leave parameter names intact. Callers check the
    # live bindings separately (for example, an already signed angle).
    while isinstance(factory, functools.partial) and not factory.args:
        factory = factory.func
    if inspect.isfunction(factory):
        return _cached_parameters(factory)
    return _parameters(factory)


def _accepts_radius(bend: gt.ComponentFactory | Component) -> bool:
    """Whether `bend` takes a `radius` keyword that shapes its geometry.

    A square `wire_corner` declares `radius` and **ignores** it, as
    gdsfactory9's does (taking a parameter is not honouring it),
    so it does not count here — a 0 radius is meaningful for it, and
    the materializer must not demand a positive one. Every other bend that
    declares the keyword uses it.

    """
    if isinstance(bend, Component):
        return False
    spec = bend
    while isinstance(spec, functools.partial):
        spec = spec.func
    if getattr(spec, "__name__", "") == "wire_corner":
        return False
    parameters = _signature_parameters(bend)
    return parameters is not None and "radius" in parameters


def _accepts_angle(bend: gt.ComponentFactory | Component) -> bool:
    """Whether `bend` accepts a signed `angle` keyword that is not already bound."""
    if not callable(bend):
        return False
    if isinstance(bend, functools.partial) and "angle" in (bend.keywords or {}):
        return False
    parameters = _signature_parameters(bend)
    return parameters is not None and "angle" in parameters


class _MeasuredBend(NamedTuple):
    cell: Component
    pin: str
    pout: str
    arms: tuple[float, float]


def _measure_bend(cell: Component) -> _MeasuredBend:
    """Measure a Manhattan bend in the order its route ports are traversed.

    A router needs two things from a bend, and only two: where each port is, and
    which way it points. The cell between them is never inspected -- it may be an
    arc, a squared corner with no curve at all, or a cell whose ports do not sit
    on its own centreline. What the planner derives from the two ports is the
    distance from each one to the crossing of the two port lines: the amount of
    each leg the bend consumes.

    For a circular arc that distance is `R*tan(angle/2)`, the geometric tangent
    length, which is why a radius looked like the thing to plan with. `radius` is
    not part of the contract: it picks and builds a bend factory, nothing more.
    The two distances may differ, as for a cell with a taper built into one end.
    """
    ports = _route_ports(cell)
    if len(ports) != 2:
        raise ValueError("a Manhattan bend needs two route ports")
    pin, pout = ports
    if pin.angle % 90 or (pout.angle - pin.angle) % 180 != 90:
        raise ValueError("a Manhattan bend needs perpendicular cardinal ports")

    def tangent(port: _gdsf.Port, other: _gdsf.Port) -> float:
        axis = int(port.angle // 90) % 2
        sign = 1 if port.angle % 360 < 180 else -1
        return _snap(sign * (port.center[axis] - other.center[axis]))

    entry, exit_length = tangent(pin, pout), tangent(pout, pin)
    if not all(math.isfinite(arm) and arm > 0 for arm in (entry, exit_length)):
        raise ValueError(
            f"expected positive bend tangent lengths, got {entry} and {exit_length}"
        )
    return _MeasuredBend(cell, pin.name, pout.name, (entry, exit_length))


def _bend_leg_reserve(cell: Component) -> tuple[str, str, float]:
    """Conservative projection for scalar planners such as the bundle router."""
    measured = _measure_bend(cell)
    return measured.pin, measured.pout, max(measured.arms)


def _straight_transform(
    cell: Component,
    start: tuple[float, float],
    direction: tuple[int, int],
    run: float,
    mirror: bool,
) -> tuple[float, float, float, bool]:
    """Align the ordered input port and check the far end before placement."""
    from gdsfactory._materializers import _transformed_center

    ports = _route_ports(cell)
    if not ports:
        # An unported polygon run uses the materializer's implicit local
        # endpoints (0, 0) and (length, 0), with links made by the spine.
        return start[0], start[1], _heading_angle(direction), mirror
    if len(ports) != 2:
        raise ValueError("a route straight needs two unambiguous route ports")
    pin, pout = ports
    if pin.angle % 90 or (pout.angle - pin.angle) % 360 != 180:
        raise ValueError("a route straight needs opposing cardinal ports")
    angle = (_heading_angle(direction) - (-pout.angle if mirror else pout.angle)) % 360
    dx, dy = _transformed_center(pin.center, 0, 0, angle, mirror)
    transform = (_snap(start[0] - dx), _snap(start[1] - dy), angle, mirror)
    end = _transformed_center(pout.center, *transform)
    if any(_snap(end[i]) != _snap(start[i] + run * direction[i]) for i in range(2)):
        raise ValueError(f"straight ports do not span the requested {run} um run")
    return transform


def _route_is_asymmetric(
    straight: gt.ComponentFactory,
    bend: gt.ComponentFactory | Component,
    from_: gt.CrossSectionSpec | None,
) -> bool:
    """Whether the profile materialized by `straight`/`bend` (or `from_`) is
    asymmetric."""
    import functools

    for factory in (straight, bend):
        if isinstance(factory, functools.partial):
            xs = (factory.keywords or {}).get("cross_section")
            if xs is not None:
                try:
                    return bool(_as_cross_section(xs).is_asymmetric())
                except Exception:
                    return False
    if from_ is not None:
        try:
            return bool(_as_cross_section(from_).is_asymmetric())
        except Exception:
            return False
    return False


def _bend_at(bend: gt.ComponentFactory | Component, radius: float) -> Component:
    """Build the bend at `radius` when it accepts that keyword (a wire corner
    has no radius), else with its defaults.

    A built bend arrives as the cell itself, not a factory, and is placed as
    built: the cell the planner measured is the cell placed.
    """
    if isinstance(bend, Component):
        return bend
    return bend(radius=radius) if _accepts_radius(bend) else bend()


class _BendHands:
    """Resolve each local hand once, shared by search and placement."""

    def __init__(
        self,
        straight: gt.ComponentFactory,
        bend: gt.ComponentFactory | Component,
        bend_right: gt.ComponentFactory | Component | None,
        radius: float,
        from_: gt.CrossSectionSpec | None,
    ) -> None:
        self.asymmetric = _route_is_asymmetric(straight, bend, from_)
        if (
            bend_right is None
            and self.asymmetric
            and not isinstance(bend, Component)
            and _accepts_angle(bend)
        ):
            bend_right = functools.partial(bend, angle=-90.0)
        self.bend = bend
        self.bend_right = bend_right
        self.radius = _snap(radius)

    @functools.cached_property
    def left(self) -> _MeasuredBend:
        return _measure_bend(_bend_at(self.bend, self.radius))

    @functools.cached_property
    def right(self) -> _MeasuredBend:
        if self.bend_right is None:
            return self.left
        return _measure_bend(_bend_at(self.bend_right, self.radius))

    def for_turn(self, turn: float, start_mirror: bool) -> _MeasuredBend:
        if self.asymmetric and start_mirror:
            turn = -turn
        return self.left if turn > 0 else self.right


_Placements = list[tuple[Component, tuple[float, float, float, bool]]]


def _materialize_bends(
    component: _gdsf.Component,
    points: np.ndarray | Sequence[tuple[float, float]],
    straight: gt.ComponentFactory,
    bend: gt.ComponentFactory | Component,
    radius: float,
    transition: gt.ComponentFactory | None = None,
    from_: gt.CrossSectionSpec | None = None,
    to: gt.CrossSectionSpec | None = None,
    *,
    bend_right: gt.ComponentFactory | Component | None = None,
    start_mirror: bool = False,
) -> None:
    for cell, transform in _plan_bends(
        points,
        straight,
        bend,
        radius,
        transition,
        from_,
        to,
        bend_right=bend_right,
        start_mirror=start_mirror,
        radius_profile=_as_cross_section(from_) if from_ is not None else None,
    ):
        component.add_ref(cell, *transform)


def _plan_bends(
    points: np.ndarray | Sequence[tuple[float, float]],
    straight: gt.ComponentFactory,
    bend: gt.ComponentFactory | Component,
    radius: float,
    transition: gt.ComponentFactory | None = None,
    from_: gt.CrossSectionSpec | None = None,
    to: gt.CrossSectionSpec | None = None,
    *,
    bend_right: gt.ComponentFactory | Component | None = None,
    start_mirror: bool = False,
    radius_profile: _gdsf.CrossSection | None,
    hands: _BendHands | None = None,
) -> _Placements:
    """Plan `straight` / `bend` along an axis-aligned polyline.

    Each straight run is shortened by the actual tangent length of the bend at
    each end. For a symmetric cross-section with a single bend, each corner places
    that bend (mirrored on a right turn). When `bend_right` is provided — or
    derived as `angle=-90` for an asymmetric cross-section whose bend accepts
    `angle` — left and right turns each place their own handed bend without
    mirroring, keeping off-center bands continuous. When an asymmetric route
    leaves a mirrored start port (`start_mirror=True`), straights and bends
    carry that mirror together so the handedness stays matched end-to-end.

    When the two ends name different cross-sections the route carries a
    transition: for now it must be a **straight** spine, and the transition
    component sits at its midpoint, with a straight run on each side. (A
    transition on a cornered spine is deferred.)

    Points and `radius` are microns. Every computed length and position is
    snapped to the grid, so floating-point noise never reaches a cache key.
    """
    radius = _snap(radius)
    spine = []
    for x, y in points:
        point = (_snap(x), _snap(y))
        if not spine or spine[-1] != point:
            spine.append(point)
    if len(spine) < 2:
        return []
    if hands is None:
        hands = _BendHands(straight, bend, bend_right, radius, from_)
    mirror_route = bool(start_mirror) and hands.asymmetric
    # A bend that **has** a radius needs a positive one; radius 0 is only
    # meaningful for a bend that turns sharply and takes no radius at all (a
    # wire corner), which a 90 degree route whose middle segment is shorter than
    # two bend radii needs.
    if radius <= 0 and (
        _accepts_radius(bend)
        or (bend_right is not None and _accepts_radius(bend_right))
    ):
        raise ValueError(
            "the bend/straight materializer needs a positive radius for a bend that has one"
        )

    if not _same_profile(from_, to):
        if transition is None:
            raise ValueError(
                "the route changes cross-section but the config has no transition"
            )
        if len(spine) != 2:
            raise ValueError(
                "a transition needs a straight spine (corners are deferred)"
            )
        start, end = spine
        heading = _unit((end[0] - start[0], end[1] - start[1]))
        angle = _heading_angle(heading)
        middle = (_snap((start[0] + end[0]) / 2), _snap((start[1] + end[1]) / 2))
        first = _snap(abs(middle[0] - start[0]) + abs(middle[1] - start[1]))
        second = _snap(abs(end[0] - middle[0]) + abs(end[1] - middle[1]))
        pieces: _Placements = []
        if first > 0:
            pieces.append((straight(length=first), (*start, angle, mirror_route)))
        pieces.append((transition(), (*middle, angle, mirror_route)))
        if second > 0:
            pieces.append((straight(length=second), (*middle, angle, mirror_route)))
        return pieces

    from gdsfactory._materializers import _plan_corners

    def bend_for(turn: float) -> tuple[Component, str, str]:
        measured = hands.for_turn(turn, start_mirror)
        return measured.cell, measured.pin, measured.pout

    if any(a[0] != b[0] and a[1] != b[1] for a, b in zip(spine, spine[1:])):
        raise ValueError("expected a Manhattan quarter turn")
    plan = _plan_corners(
        np.asarray(spine),
        bend_for,
        only_90=True,
        off_grid=False,
        profile=radius_profile,
        strict=True,
        reflection=mirror_route if hands.asymmetric else None,
    )
    if plan.declined:
        raise ValueError("the bend radius does not fit the polyline")

    if any(leg.bend is None for leg in plan.legs[:-1]):
        raise ValueError("expected a Manhattan quarter turn")

    placements: _Placements = []
    for leg in plan.legs:
        start = (_snap(leg.start[0]), _snap(leg.start[1]))
        dx, dy = _snap(leg.end[0] - start[0]), _snap(leg.end[1] - start[1])
        run = _snap(abs(dx) + abs(dy))
        if run > 0:
            cell = straight(length=run)
            transform = _straight_transform(
                cell, start, _unit((dx, dy)), run, mirror_route
            )
            placements.append((cell, transform))
        if leg.bend is not None:
            placements.append(leg.bend)
    return placements


def _materialize_config(
    component: _gdsf.Component,
    config: Mapping[str, object],
    points: np.ndarray | Sequence[tuple[float, float]],
    from_: gt.CrossSectionSpec | None = None,
    to: gt.CrossSectionSpec | None = None,
    frames: tuple[_Frame | None, _Frame | None] = (None, None),
) -> None:
    """Turn one route's polyline into physical form on `component`.

    `config` is the serializable routing config, chiefly its `kind`. A
    `polygons` kind sweeps the `from_` profile along `points`; a `function`
    kind runs a declared materializer. `from_` / `to` are the route's end
    cross-section references (the spine's virtual ends); when
    they differ the route carries a transition. `points` and the config's
    `radius` are microns.
    """
    from gdsfactory._materializers import Spine

    def endpoint(
        index: int, profile: gt.CrossSectionSpec | None
    ) -> _gdsf.Port | gt.CrossSectionSpec | None:
        frame = frames[index]
        if frame is None:
            return profile
        x, y = points[index]
        return _gdsf.Port(
            center=(float(x), float(y)),
            orientation=frame["angle"],
            cross_section=_as_cross_section(profile),
            mirror=frame["mirror"],
        )

    spine = Spine(
        points, endpoint(0, from_), endpoint(-1, to if to is not None else from_)
    )
    if (
        frames[0] is not None
        and frames[1] is not None
        and spine.uniform
        and spine.start.cross_section.is_asymmetric()
        and spine.start.mirror == spine.end.mirror
    ):
        raise ValueError("incompatible handedness at asymmetric route terminals")
    _materialize_config_spines(component, config, [spine])


def _has_placement_pass(
    value: object,
) -> TypeIs[_Materializer | ConfiguredMaterializer]:
    return hasattr(value, "place")


def _materialize_config_spines(
    component: _gdsf.Component, config: Mapping[str, object], spines: list[Spine]
) -> None:
    """Materialize a work-list of spines with one serializable config.

    A `function` kind runs the declared materializer **once**, over every spine,
    so a pass that reads across spines (a crossing) sees them all; a `polygons`
    kind sweeps each spine's own profile and links its two ends.
    """
    from gdsfactory._materializers import _sweep, require_placed

    kind = _kind(config)
    if "function" in kind:
        # The function is the implementation: resolve the
        # materializer factory and run it over the spines.
        #
        spec = kind["function"]
        wrapper = _resolve_materializer(spec["name"])
        # `.place` binds and canonicalizes the config exactly as a direct call
        # would, so the route runs the same realization the store keys.
        place = wrapper.place if _has_placement_pass(wrapper) else wrapper
        params = {
            name: _rehydrate(value)
            for name, value in (
                json.loads(spec["params"]) if spec.get("params") else {}
            ).items()
        }
        # The driver is the terminal caller: the materializer is a pass and
        # returns its leftovers, and a route that is materialized must be
        # complete.
        #
        require_placed(place(component, spines, **params))
        return
    if "polygons" in kind:
        for spine in spines:
            _sweep(component, spine)
        return
    raise ValueError(f"unknown materializer kind {kind!r}")


def _route_modules(routes: Iterable[_RouteSpec]) -> set[str]:
    """The project modules a batch's route specs name.

    Importing them registers the pcells and (non-built-in) cross-sections their
    configs reference.
    """
    modules: set = set()
    for route in routes:
        config = route["config"]
        kind = _kind(config)
        if "function" in kind:
            # A function materializer is a declared factory: import its module
            # so the wrapper resolves.
            #
            name = kind["function"].get("name", "")
            if "." in name and not name.startswith("gdsf.builtin."):
                modules.add(module_of(name))
        for reference in (route.get("from"), route.get("to")):
            definition = (
                reference.get("definition", "") if isinstance(reference, dict) else ""
            )
            if (
                isinstance(definition, str)
                and "." in definition
                and not definition.startswith("gdsf.builtin.")
            ):
                modules.add(module_of(definition))
    return modules


def materialize_routes(routes: Iterable[_RouteSpec]) -> dict[str, list[_Placement]]:
    """Materialize several route specs into content-addressed cells.

    `routes` is an iterable of `{"name", "config", "points", "from", "to"}`,
    the serializable form a host builds. Every named project module is imported
    first, so the pcells and cross-sections the configs name are registered; then
    the routes are materialized inside one `gdsfactory.build()`, so every child cell
    they place is published in one write, and each route cell
    is stored content-addressed. Points and the config's `radius` are microns. Returns `{name: [(cell, (x, y, angle, mirror))]}`: the
    cells each route places (see `route_placements`), led by one cell of the
    shapes a declared materializer drew on the route itself, placed at the
    origin, when it drew any.
    """
    specs = list(routes)
    for module_name in sorted(_route_modules(specs)):
        if module_name:
            importlib.import_module(module_name)
    built = []
    with build():
        for spec in specs:
            component = Component(spec["name"])
            _materialize_config(
                component,
                spec["config"],
                [(x, y) for x, y in spec["points"]],
                from_=spec.get("from"),
                to=spec.get("to"),
                frames=spec.get("frames", (None, None)),
            )
            # A declared materializer's own shapes (one that sweeps polygons
            # into the route instead of placing cells, as an electrical metal
            # route does) become one stored cell at the origin, remembered
            # inside the build so it is published with the batch; dropped, the
            # app has no geometry for the route. A built-in `polygons` kind
            # returns none: the composer sweeps its spine itself.
            shapes = (
                _own_shapes_cell(component)
                if "function" in _kind(spec["config"])
                else None
            )
            built.append((spec["name"], component, shapes))
    return {
        name: ([(shapes, (0.0, 0.0, 0.0, False))] if shapes else [])
        + route_placements(component)
        for name, component, shapes in built
    }


def _own_shapes_cell(component: _gdsf.Component) -> str | None:
    """Store the route component's own polygons, paths and labels as one bare
    cell and return its content-addressed name, or `None` when the route only
    places cells. Call it inside a `gdsfactory.build()`: the cell is published with
    that build's write."""
    from gdsfactory._session import _store

    shapes = Component(f"{component.name}.shapes")
    found = False
    for layer in component.layer_pairs():
        if component.polygon_contours(layer):
            shapes._copy_polygons_from(component, layer, layer)
            found = True
        for width, points in component.paths(layer):
            shapes.add_path(layer, width, points)
            found = True
    for text, x, y, layer, datatype in component.labels():
        shapes.add_label((layer, datatype), x, y, text)
        found = True
    if not found:
        return None
    return _store().remember_cell(shapes)


def route_placements(component: _gdsf.Component) -> list[_Placement]:
    """A route's cells as `(cell, (x, y, angle, mirror))`, in placement order.

    A route materializes **inside its host**: the
    composed cell references each of the route's cells itself, exactly as
    gdsfactory9 does, rather than one cell that holds them — so a caller counting
    the composed cell's instances counts every bend and straight, and no
    route-only cell is invented.

    """
    placed = []
    for instance in component.insts:
        transform = instance.dtrans
        placed.append(
            (
                instance.cell.cell_name(),
                (
                    transform.disp.x,
                    transform.disp.y,
                    transform.angle,
                    bool(transform.mirror),
                ),
            )
        )
    return placed


type _Anchor = _gdsf.Port | tuple[float, float] | tuple[float, float, float | None]


def _anchor(point: _Anchor) -> tuple[float, float, float | None]:
    """A port-like endpoint as `(x, y, angle)` in microns.

    A `Port` (or a placement's port) supplies its own anchor and outward angle;
    an `(x, y)` or `(x, y, angle)` tuple is taken as given.
    """
    if hasattr(point, "x") and hasattr(point, "y"):
        return (_snap(point.x), _snap(point.y), float(getattr(point, "angle", 0.0)))
    if len(point) >= 3:
        return (
            _snap(point[0]),
            _snap(point[1]),
            None if point[2] is None else float(point[2]),
        )
    return (_snap(point[0]), _snap(point[1]), 0.0)


def _leaves_horizontally(angle: float) -> bool:
    """Whether an outward `angle` (degrees) leaves a port horizontally."""
    radians = math.radians(angle)
    return abs(math.cos(radians)) >= abs(math.sin(radians))


def _simplify_spine(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Drop duplicates, collinear interiors and reversal spurs.

    The Python twin of `gdsf-types`' `simplify_spine`; a draft that moves to
    `gdsf-sdk` (and reuses the Rust rule) when it stabilizes.
    """
    out = []
    for point in points:
        if not out or out[-1] != point:
            out.append(point)
    index = 1
    while index + 1 < len(out):
        ax, ay = out[index - 1]
        bx, by = out[index]
        cx, cy = out[index + 1]
        cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if cross == 0:
            out.pop(index)
            index = max(1, index - 1)
        else:
            index += 1
    return out


def route_spine(
    from_: _Anchor,
    to: _Anchor,
    waypoints: npt.ArrayLike = (),
    *,
    free: bool | None = None,
    from_direction: str | None = None,
    to_direction: str | None = None,
) -> npt.NDArray[np.float64]:
    """The shared Rust spine between two endpoints, in microns.

    Ports and `(x, y, angle)` tuples constrain the endpoint direction.
    `(x, y, None)` permits an unconstrained standalone endpoint. Stored graph
    junctions pass `from_direction` / `to_direction` as north, east, south or west
    to preserve their reserved cardinal approaches, even with free interiors.
    `free=True` preserves a literal polyline, including a bare diagonal;
    `free=False` repairs endpoint legs along the Manhattan axes. When omitted,
    diagonals between interior waypoints infer intent for compatibility.
    Stored routing graphs always pass their explicit intent.
    """
    waypoints = np.asarray(waypoints, dtype=np.float64)
    if waypoints.size == 0:
        waypoints = waypoints.reshape((0, 2))
    if waypoints.ndim != 2 or waypoints.shape[1] != 2:
        raise ValueError(f"waypoints must have shape (N, 2), got {waypoints.shape}")
    return np.asarray(
        _gdsf._endpoint_spine(
            _anchor(from_),
            _anchor(to),
            [tuple(point) for point in waypoints.tolist()],
            free,
            from_direction,
            to_direction,
        ),
        dtype=np.float64,
    )


def _route_ports(
    inst: _gdsf.Instance | _gdsf.Component, domain: str | None = None
) -> list[_gdsf.Port]:
    """The ports of a placed route cell that participate in the route chain."""
    ports = list(inst.ports)
    if len(ports) <= 2:
        return ports
    if domain in ("optical", "electrical"):
        matching = [port for port in ports if getattr(port, "domain", None) == domain]
        if len(matching) == 2:
            return matching
    by_name = {port.name: port for port in ports}
    for first, second in (("o1", "o2"), ("e1", "e2")):
        if first in by_name and second in by_name:
            return [by_name[first], by_name[second]]
    return ports


def _connect(component: _gdsf.Component, a: _gdsf.Port, b: _gdsf.Port) -> None:
    """Record a route join, through a virtual port if either end is one."""
    from gdsfactory._materializers import link

    link(component, a, b)


def _record_route(
    component: _gdsf.Component,
    port1: _gdsf.Port,
    port2: _gdsf.Port,
    placed: Sequence[_gdsf.Instance],
    *,
    points: np.ndarray | Sequence[tuple[float, float]] | None = None,
    ordered: bool = False,
    ports_of: Callable[[_gdsf.Instance], list[_gdsf.Port]] | None = None,
) -> None:
    """Record connectivity for a route between `port1` and `port2`.

    - When the route placed no instances (polygon sweep or zero-length route),
      records a direct routed connection between `port1` and `port2`.
    - When `ordered` is true (e.g. `bends_and_straights`), links `port1`
      through the placed instances in spine order to `port2`.
    - Otherwise (custom `@materializer`), matches coincident ports among the
      placed instances and endpoints, and bridges any remaining gap (for
      example tapers at the ends joined by an extruded polygon) so `port1` and
      `port2` stay connected.

    `ports_of(inst)` picks the instance ports that belong to this route; by
    default a placed cell's two route ports. Several routes materialized
    together pass the ports that lie on each route's own spine, so a crossing
    joins each route through its own axis.
    """
    if not placed:
        _connect(component, port1, port2)
        return

    domain = getattr(port1, "domain", None) or getattr(port2, "domain", None)
    if ports_of is None:

        def ports_of(inst: _gdsf.Instance) -> list[_gdsf.Port]:
            return _route_ports(inst, domain)

    if ordered:
        start_end, stop_end = port1, port2
        if (
            points is not None
            and len(points) >= 2
            and hasattr(port1, "center")
            and hasattr(port2, "center")
        ):
            p_first = (float(points[0][0]), float(points[0][1]))
            p_last = (float(points[-1][0]), float(points[-1][1]))
            c1 = (float(port1.center[0]), float(port1.center[1]))
            c2 = (float(port2.center[0]), float(port2.center[1]))
            d_fwd = math.hypot(p_first[0] - c1[0], p_first[1] - c1[1]) + math.hypot(
                p_last[0] - c2[0], p_last[1] - c2[1]
            )
            d_rev = math.hypot(p_first[0] - c2[0], p_first[1] - c2[1]) + math.hypot(
                p_last[0] - c1[0], p_last[1] - c1[1]
            )
            if d_rev + 1e-6 < d_fwd:
                start_end, stop_end = port2, port1

        pairs = [ports_of(inst) for inst in placed]
        if all(len(ports) >= 2 for ports in pairs):
            _connect(component, start_end, pairs[0][0])
            for prev, nxt in zip(pairs, pairs[1:]):
                _connect(component, prev[1], nxt[0])
            _connect(component, pairs[-1][1], stop_end)
            return

    # Unordered / general materializer: match coincident ports among endpoints
    # and newly placed instances.
    nodes: list[tuple[tuple[str, int], _gdsf.Port, tuple[float, float]]] = []
    start_idx: int | None = None
    stop_idx: int | None = None
    if hasattr(port1, "center"):
        start_idx = len(nodes)
        nodes.append(
            (("end", 0), port1, (float(port1.center[0]), float(port1.center[1])))
        )
    if hasattr(port2, "center"):
        stop_idx = len(nodes)
        nodes.append(
            (("end", 1), port2, (float(port2.center[0]), float(port2.center[1])))
        )
    inst_nodes: dict[int, list[int]] = {}
    for idx, inst in enumerate(placed):
        bucket = []
        for port in ports_of(inst):
            node_idx = len(nodes)
            nodes.append(
                (("inst", idx), port, (float(port.center[0]), float(port.center[1])))
            )
            bucket.append(node_idx)
        inst_nodes[idx] = bucket

    tol = 1e-2
    candidates: list[tuple[float, int, int]] = []
    for i in range(len(nodes)):
        owner_i, _, (xi, yi) = nodes[i]
        for j in range(i + 1, len(nodes)):
            owner_j, _, (xj, yj) = nodes[j]
            if owner_i == owner_j:
                continue
            if owner_i[0] == "end" and owner_j[0] == "end":
                continue
            dist = math.hypot(xi - xj, yi - yj)
            if dist <= tol:
                candidates.append((dist, i, j))
    candidates.sort(key=lambda item: item[0])

    matched: set[int] = set()
    adj: dict[int, set[int]] = {i: set() for i in range(len(nodes))}
    for bucket in inst_nodes.values():
        for a in bucket:
            for b in bucket:
                if a != b:
                    adj[a].add(b)
    for _, i, j in candidates:
        if i in matched or j in matched:
            continue
        matched.add(i)
        matched.add(j)
        _connect(component, nodes[i][1], nodes[j][1])
        adj[i].add(j)
        adj[j].add(i)

    # If the endpoints are not yet connected through the matched cells (e.g. a
    # hybrid materializer placing tapers plus a polygon wire, or a 0-port
    # polygon cell), bridge their open ends so the route still records
    # connectivity.
    if start_idx is not None and stop_idx is not None:

        def reachable(root: int) -> set[int]:
            seen = {root}
            stack = [root]
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            return seen

        from_start = reachable(start_idx)
        if stop_idx not in from_start:
            from_stop = reachable(stop_idx)
            open_start = next(
                (
                    nodes[k][1]
                    for k in from_start
                    if k != start_idx and k not in matched
                ),
                port1,
            )
            open_stop = next(
                (nodes[k][1] for k in from_stop if k != stop_idx and k not in matched),
                port2,
            )
            _connect(component, open_start, open_stop)


def _run_materializer(
    component: _gdsf.Component,
    materializer: _Materializer
    | ConfiguredMaterializer
    | Callable[..., list[Spine] | None]
    | Mapping[str, object]
    | None,
    spines: list[Spine],
) -> list[_gdsf.Instance]:
    """Materialize the work-list `spines` into `component`, checked.

    `materializer` is a materializer in any of its faces: `None` (the built-in
    profile sweep), a serializable config dict, a configured or
    declared materializer (`.place`), or a plain `(c, spines) -> leftovers`
    callable such as a `chain` of passes. Each sees every spine in **one** call
    (the materializer contract is a work-list), and the route
    must be complete.

    It runs over a scratch component and its work is copied into `component`
    only when every spine was placed, so a route that fails part-way leaves
    nothing behind instead of half of itself. Returns the newly copied
    instances in placement order.
    """
    from gdsfactory._materializers import _run_atomic_with_copies, require_placed

    if materializer is None:
        # The built-in fallback: sweep the route's own profile.
        materializer = {"kind": {"polygons": {}}}

    def run(target: _gdsf.Component) -> list[Spine]:
        if isinstance(materializer, Mapping):
            _materialize_config_spines(target, materializer, spines)
            return []
        if _has_placement_pass(materializer):
            return list(materializer.place(target, spines) or ())
        if callable(materializer):
            return list(materializer(target, spines) or ())
        raise TypeError(f"not a materializer: {materializer!r}")

    leftover, copies = _run_atomic_with_copies(component, run, spines)
    require_placed(leftover)
    return copies


def _count_bends90(instances: Sequence[_gdsf.Instance]) -> int:
    """Count placed cells whose two route ports are perpendicular."""
    count = 0
    for inst in instances:
        ports = _route_ports(inst)
        if len(ports) == 2:
            p1, p2 = ports
            if (round(p2.angle - p1.angle) % 180) == 90:
                count += 1
    return count


def _build_routes(
    spines: Sequence[Spine], placed: Sequence[_gdsf.Instance]
) -> list[Route]:
    """Build one `Route` per spine from the instances placed for the batch."""
    from gdsfactory._materializers import Route

    if not spines:
        return []
    if len(spines) == 1:
        one = spines[0]
        insts = tuple(placed)
        return [
            Route(
                one,
                instances=insts,
                n_bend90=_count_bends90(insts),
                layer=one.start.layer,
                width=one.start.width,
            )
        ]
    boxes = _instance_boxes(placed) if placed else []
    routes: list[Route] = []
    for one in spines:
        insts = (
            tuple(inst for inst, _ in _on_spine(placed, one.points, boxes=boxes))
            if placed
            else ()
        )
        routes.append(
            Route(
                one,
                instances=insts,
                n_bend90=_count_bends90(insts),
                layer=one.start.layer,
                width=one.start.width,
            )
        )
    return routes


def _distance_to_polyline(
    point: tuple[float, float], points: np.ndarray | Sequence[tuple[float, float]]
) -> float:
    """The distance from `point` to the polyline `points`, in microns."""
    p = np.asarray(point, dtype=float)
    pts = np.asarray(points, dtype=float)
    best = math.inf
    for a, b in zip(pts[:-1], pts[1:]):
        d = b - a
        span = float(np.dot(d, d))
        t = 0.0 if span == 0 else min(1.0, max(0.0, float(np.dot(p - a, d)) / span))
        best = min(best, float(np.hypot(*(p - (a + t * d)))))
    return best


def _instance_boxes(placed: Sequence[_gdsf.Instance]) -> list[tuple[float, ...]]:
    """Each instance's `(xmin, ymin, xmax, ymax)`, to skip far-away cells."""
    boxes = []
    for inst in placed:
        (x0, y0), (x1, y1) = inst.bbox
        boxes.append((float(x0), float(y0), float(x1), float(y1)))
    return boxes


def _distances_to_polyline(centres: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Each centre's distance to the polyline `points`, vectorised over centres."""
    best = np.full(len(centres), np.inf)
    for a, b in zip(points[:-1], points[1:]):
        span = b - a
        length = float(np.dot(span, span))
        if length == 0:
            distance = np.hypot(*(centres - a).T)
        else:
            t = np.clip(((centres - a) @ span) / length, 0.0, 1.0)
            closest = a + t[:, None] * span
            distance = np.hypot(*(centres - closest).T)
        best = np.minimum(best, distance)
    return best


def _on_spine(
    placed: Sequence[_gdsf.Instance],
    points: np.ndarray | Sequence[tuple[float, float]],
    tol: float = 1e-2,
    boxes: Sequence[Sequence[float]] | None = None,
) -> list[tuple[_gdsf.Instance, list[_gdsf.Port]]]:
    """The placed instances on one spine, each with its ports that lie on that
    spine, as `(inst, ports)`. A crossing lies on two spines, and belongs to
    each through the axis on it.

    `boxes` (see `_instance_boxes`) skips the cells whose bounding box is
    nowhere near the spine before any port is tested: a bundle of a hundred
    routes otherwise tests every cell's ports against every spine. The port
    test itself runs over all candidates at once.
    """
    pts = np.asarray(points, dtype=float)
    if boxes is None:
        boxes = _instance_boxes(placed)
    low = pts.min(axis=0) - tol
    high = pts.max(axis=0) + tol
    near, ports = [], []
    for inst, box in zip(placed, boxes, strict=True):
        if box[0] > high[0] or box[2] < low[0] or box[1] > high[1] or box[3] < low[1]:
            continue
        near.append(inst)
        ports.append(list(inst.ports))
    if not near:
        return []
    centres = np.array(
        [port.center for inst_ports in ports for port in inst_ports], dtype=float
    ).reshape(-1, 2)
    close = _distances_to_polyline(centres, pts) <= tol
    found = []
    at = 0
    for inst, inst_ports in zip(near, ports, strict=True):
        picked = [
            port
            for port, keep in zip(inst_ports, close[at : at + len(inst_ports)])
            if keep
        ]
        at += len(inst_ports)
        if picked:
            found.append((inst, picked))
    return found


def _record_routes(
    component: _gdsf.Component,
    placed: Sequence[_gdsf.Instance],
    spines: Sequence[Spine],
) -> None:
    """Record each spine's route through the cells that lie on it.

    This is how connectivity is recovered for work a materializer placed
    without linking it (it drew the route itself, or the cells were copied from
    the scratch component an atomic run uses): the cells' coincident ports say
    what joins what, and each crossing joins each route through its own axis.
    """
    if len(spines) == 1:
        one = spines[0]
        _record_route(component, one.start, one.end, list(placed), points=one.points)
        return
    boxes = _instance_boxes(placed)
    for one in spines:
        on = _on_spine(placed, one.points, boxes=boxes)
        ports = {id(inst): inst_ports for inst, inst_ports in on}
        _record_route(
            component,
            one.start,
            one.end,
            [inst for inst, _ in on],
            points=one.points,
            ports_of=lambda inst, ports=ports: ports[id(inst)],
        )


def route(
    component: _gdsf.Component,
    spines: Spine | ErrorSpine | Sequence[Spine | ErrorSpine],
    materializer: _Materializer
    | ConfiguredMaterializer
    | Callable[..., list[Spine] | None]
    | Mapping[str, object]
    | None = None,
) -> list[Route]:
    """Materialize spines with a generic pass, configuration or profile sweep.

    If you have a declared materializer, call it directly: `mat(component, spines)`.
    Use `gf.route` when you need to handle the other representations too.

    A `gf.ErrorSpine` in the input rejects the entire batch before placement.
    `spines` is one `gf.Spine` or a list of them; each spine's ends are the
    ports it joins. `materializer` runs **once** over all of them, checked: a
    configured or declared materializer, a serializable config, any
    `(c, spines) -> leftovers` callable such as a `chain` of passes, or `None`
    for the built-in sweep of each spine's own profile. For example,
    `gf.route(component, gf.plan.spine([(p1, p2)], waypoints=waypoints))`
    sweeps the proposed path without placing bend cells.

    The passes record each route's connectivity as they place it. A
    materializer that records none (one that calls `gf.extrude` itself, say)
    gets it from geometry instead: coincident ports along each spine. Returns
    one `gf.Route` per input spine in input order.
    """
    from gdsfactory._materializers import (
        Route,
        Spine,
        _checked_batch,
        _placed_hint,
        link,
    )
    from gdsfactory._planning import ErrorSpine

    if not isinstance(spines, (Spine, ErrorSpine, list, tuple)):
        raise TypeError(
            f"gf.route takes a gf.Spine or a list of them: {_placed_hint(spines)}"
        )
    all_spines = _checked_batch(spines)
    # A spine of no length (two coincident ports) has nothing to place: its
    # ends are simply joined. The join is recorded only once the rest of the
    # batch placed, so a batch that fails leaves no connection behind either --
    # with every spine of no length, the joins are the whole route.
    joined_indices = [i for i, one in enumerate(all_spines) if one.length < 5e-4]
    active_indices = [i for i, one in enumerate(all_spines) if one.length >= 5e-4]
    active = [all_spines[i] for i in active_indices]
    if not active:
        routes = []
        for one in all_spines:
            link(component, one.start, one.end)
            routes.append(
                Route(one, instances=(), layer=one.start.layer, width=one.start.width)
            )
        return routes
    copies = _run_materializer(component, materializer, active)
    for i in joined_indices:
        one = all_spines[i]
        link(component, one.start, one.end)
    active_routes = _build_routes(active, copies)
    by_index: dict[int, Route] = dict(zip(active_indices, active_routes, strict=True))
    for i in joined_indices:
        one = all_spines[i]
        by_index[i] = Route(
            one, instances=(), layer=one.start.layer, width=one.start.width
        )
    return [by_index[i] for i in range(len(all_spines))]
