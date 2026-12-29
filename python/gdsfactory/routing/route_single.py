"""Single-route conveniences: `route_single` and `route_single_electrical`.

Each computes a backbone and materializes it through `gdsfactory.route`; it places no geometry of its own. `route_single` is
bends-and-straights; `route_single_electrical` sweeps the metal profile (a
mitered path, as kfactory's `place_single_wire`).

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, cast

import numpy as np
from numpy.typing import NDArray

import gdsfactory as gf
from gdsfactory._migration import MirrorAdded, MirrorTypeDivergence, mirrors
from gdsfactory._params import _cell_builder, _param
from gdsfactory._resolve import (
    _definition,
    _resolve_cell_name,
    _spec_name,
    _spec_settings,
)
from gdsfactory._routes import (
    _BendHands,
    _declared_radius,
    _default_radius,
    _signature_parameters,
)

from ._manhattan import _plan_handed, route_manhattan
from ._smart import route_smart
from ._trans import _dbu, _trans_of, _um

if TYPE_CHECKING:
    from typing import Sequence

    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory._routes import _Anchor, _Placements
    from gdsfactory.routing.route_bundle import Route as PlacedRoute
    from gdsfactory.typings import (
        ComponentSpec,
        CrossSectionSpec,
        LayerSpec,
        Port,
        WayPoints,
    )


__all__ = ["route_single", "route_single_electrical"]

_HEADING_TOLERANCE = 1e-3


if TYPE_CHECKING:
    _Bend = (
        gt.ComponentSpecOrComponent
        | tuple[gt.ComponentSpecOrComponent, gt.ComponentSpecOrComponent]
    )

_BARE_FACTORIES: dict[int, gt.ComponentFactory] = {}


def _bend_pair(
    bend: _Bend | None,
) -> tuple[gt.ComponentSpecOrComponent | None, gt.ComponentSpecOrComponent | None]:
    """Normalize `bend` into `(left_spec, right_spec_or_None)`.

    A 2-tuple is `(left_bend, right_bend)` for asymmetric cross-sections; any
    other tuple length raises `ValueError`.
    """
    if isinstance(bend, tuple):
        if len(bend) != 2:
            raise ValueError(
                f"bend tuple must have 2 elements (left_bend, right_bend), got {len(bend)}"
            )
        return bend[0], bend[1]
    return bend, None


def _bend_radius(bend: _Bend | None) -> float | None:
    """The radius of a pre-built bend component (or 2-tuple of them), if any."""
    left, _ = _bend_pair(bend)
    return _declared_radius(left) if isinstance(left, gf.Component) else None


def _factory(
    spec: gt.ComponentSpecOrComponent | None, default: str
) -> gt.ComponentFactory | gf.Component:
    """A cell spec as its factory wrapper: a name resolved, or a wrapper itself.

    SDK implementations already have a cell wrapper. Only a bare user
    callable needs decorating on first use.

    """
    import functools
    import importlib

    def bind(
        target: gt.ComponentFactory | gf.Component, settings: dict[str, object]
    ) -> gt.ComponentFactory | gf.Component:
        if not settings:
            return target
        if not callable(target):
            raise TypeError("cannot bind settings to a built component")
        return functools.partial(target, **settings)

    if isinstance(spec, functools.partial):
        # Live partials bypass reference encoding, so resolve an SDK
        # implementation to its public wrapper here, just as `_param` does.
        name, builder = _cell_builder(spec.func)
        if builder is None:
            raise ValueError(f"no cell factory named {name!r}")
        if builder is spec.func:
            return spec
        return functools.partial(builder, *spec.args, **spec.keywords)
    if isinstance(spec, gf.Component):
        return spec
    if isinstance(spec, dict):
        if "definition" in spec:
            if spec.get("kind", "cell") != "cell":
                raise ValueError(f"not a cell reference: {spec.get('kind')!r}")
            definition = _definition(spec)
            if "@" in definition:
                return gf.get_component(spec)
            from gdsfactory._resolve import _rehydrate

            base = _factory(definition, default)
            params = {
                key: _rehydrate(value)
                for key, value in _spec_settings(spec, "params").items()
            }
            return bind(base, params)
        from gdsfactory.pdk import _check_spec_keys, component_settings

        _check_spec_keys(spec, component_settings)
        name = _spec_name(spec)
        base = _factory(name, default)
        settings = _spec_settings(spec)
        return bind(base, settings)
    if spec is None or spec == "":
        # An omitted factory is an SDK choice, not a request to resolve
        # a short name. A project straight may not even accept the profile.
        return getattr(gf.c, default)
    if not isinstance(spec, str):
        if getattr(spec, "cell_name", None) is None:
            wrapper = _BARE_FACTORIES.get(id(spec))
            if wrapper is None:
                if not callable(spec):
                    raise TypeError("expected a cell factory")
                name, builder = _cell_builder(spec)
                if builder is None:
                    raise ValueError(f"no cell factory named {name!r}")
                if builder is not spec:
                    return builder
                wrapper = gf.cell(spec)
                _BARE_FACTORIES[id(spec)] = wrapper
            return wrapper
        return spec
    name = _resolve_cell_name(spec)
    module = importlib.import_module(gf.module_of(name))
    return getattr(module, gf.leaf_of(name))


def _default_cells(
    cross_section: gf.cross_section.CrossSectionSpec | None,
    radius: float,
    bend: _Bend | None,
    straight: gt.ComponentSpecOrComponent | None,
) -> tuple[
    gt.ComponentSpecOrComponent
    | tuple[gt.ComponentSpecOrComponent, gt.ComponentSpecOrComponent],
    gt.ComponentSpecOrComponent,
]:
    """Resolve a `None`/name/`""` bend/straight (or `(left, right)` bend tuple)
    to its factory, as gdsfactory9 does.

    With no `bend`, the cross-section's domain decides: an electrical one takes
    a square corner, any other an Euler bend. For an asymmetric cross-section
    with a single bend factory that accepts `angle`, returns a `(left, right)`
    pair with `angle=-90.0` on the right turn so off-center bands stay
    continuous without mirroring.
    """
    import functools

    import gdsfactory as gf
    from gdsfactory._routes import _accepts_angle

    from .utils import get_default_bend

    left_spec, right_spec = _bend_pair(bend)

    # gdsfactory builds `get_component(bend, cross_section=cross_section,
    # radius=radius)` once and routes with those components, so the route's own
    # straights and corners sit on its profile. gdsfactory10 holds factory references
    # and materializes them with `length`/`radius` only, so without this a
    # `metal_routing` fanout would take `strip` straights. A `functools.partial`
    # is already a spec the parameter form carries.
    #
    profile = None
    if cross_section is not None:
        profile = gf.get_cross_section(cross_section)

    def specialized(
        spec: gt.ComponentSpecOrComponent | None, fallback: str
    ) -> gt.ComponentFactory | gf.Component:
        if isinstance(spec, functools.partial) and spec.args:
            raise TypeError(
                "partial factory and callback arguments must be bound by keyword"
            )
        factory = _factory(spec, fallback)
        if not callable(factory):
            return factory
        parameters = _signature_parameters(factory) or ()
        bound = factory.keywords if isinstance(factory, functools.partial) else {}
        kwargs = {}
        if (
            profile is not None
            and "cross_section" in parameters
            and "cross_section" not in bound
        ):
            kwargs["cross_section"] = profile
        # The materializer places **floorplan-sized** bends:
        # a route's `radius` is the circular footprint its bend occupies, so an
        # Euler bend is pinned to `with_arc_floorplan=True`. The spine router
        # assumes the same circular footprint.
        #
        if "with_arc_floorplan" in parameters and "with_arc_floorplan" not in bound:
            kwargs["with_arc_floorplan"] = True
        return functools.partial(factory, **kwargs) if kwargs else factory

    default_bend = (
        get_default_bend(profile.domain, profile)
        if profile is not None
        else "bend_euler"
    )
    left = specialized(left_spec, default_bend)
    if right_spec is not None:
        right = specialized(right_spec, "bend_euler")
    elif (
        profile is not None
        and profile.is_asymmetric()
        and callable(left)
        and _accepts_angle(left)
    ):
        right = functools.partial(left, angle=-90.0)
    else:
        right = None
    bend_out = (left, right) if right is not None else left
    return bend_out, specialized(straight, "straight")


def _takes_radius(bend: _Bend | None) -> bool:
    """Whether a route's bend is built at the route's radius.

    A built bend has a radius when its settings record one. A factory has one
    when it declares a `radius` keyword, whatever its default: `radius=None`
    is gdsfactory9's "the profile's radius", not a square corner. A square
    corner (`wire_corner`) takes the keyword and ignores it, so it has none;
    this is the materializer's own test (`_accepts_radius`).
    """
    if isinstance(bend, tuple):
        left, right = bend
        return _takes_radius(left) or _takes_radius(right)
    if isinstance(bend, gf.Component):
        return _declared_radius(bend) is not None
    try:
        factory = _factory(bend, "bend_euler")
        if not callable(factory):
            return False
    except (TypeError, ValueError):
        return False
    from gdsfactory._routes import _accepts_radius

    return _accepts_radius(factory)


def _require_bend_radius(
    cross_section: gf.cross_section.CrossSectionSpec | None,
    radius: float,
    bend: _Bend | None,
) -> None:
    """Raise as gdsfactory9 when the route's bends are tighter than its profile allows.

    A bend below the profile's `radius_min` raises unless it is built with
    `allow_min_radius_violation=True`. The check runs here, in
    the router, and not only in the bend's body: a cached bend is returned
    without running its body, so the router checks the radius its bends are
    built at against the route's own profile.
    """
    import functools

    if isinstance(bend, tuple):
        left, right = bend
        _require_bend_radius(cross_section, radius, left)
        _require_bend_radius(cross_section, radius, right)
        return
    if cross_section is None or not _takes_radius(bend):
        return
    if isinstance(bend, functools.partial) and bend.keywords.get(
        "allow_min_radius_violation"
    ):
        return
    settings = getattr(bend, "settings", None)
    if (
        settings is not None
        and not callable(bend)
        and settings.get("allow_min_radius_violation", None)
    ):
        return
    profile = gf.get_cross_section(cross_section)
    if not getattr(profile, "radius_min", None):
        return
    from gdsfactory.cross_section.utils import validate_radius

    effective = _declared_radius(bend) if isinstance(bend, gf.Component) else radius
    if effective is not None:
        validate_radius(profile, effective)


def _without_collinear(
    points: np.ndarray | Sequence[tuple[float, float]],
) -> NDArray[np.float64]:
    """An `(N, 2)` polyline without its collinear intermediate points.

    A collinear point is not a corner: it is dropped, as gdsfactory9's
    `_ensure_manhattan_waypoints` does, or a materializer reads it as a
    degenerate turn. A point where the polyline doubles back on itself is
    not collinear but a 180° turn no bend can draw, so it raises.
    """
    spine = np.asarray(points, dtype=np.float64)
    if spine.ndim != 2 or spine.shape[1] != 2:
        raise ValueError(f"waypoints must have shape (N, 2), got {spine.shape}")
    if len(spine) <= 2:
        return spine
    kept = [spine[0]]
    for index in range(1, len(spine) - 1):
        before = spine[index] - kept[-1]
        after = spine[index + 1] - spine[index]
        if abs(before[0] * after[1] - before[1] * after[0]) > 1e-9:
            kept.append(spine[index])
        elif float(np.dot(before, after)) < 0:
            x, y = (float(v) for v in spine[index])
            raise ValueError(f"waypoints double back on themselves at ({x:g}, {y:g})")
    kept.append(spine[-1])
    return np.asarray(kept, dtype=np.float64)


def _spine_between(
    port1: gf.Port | SimpleNamespace | _Anchor,
    port2: gf.Port | SimpleNamespace | _Anchor,
    points: np.ndarray | Sequence[tuple[float, float]],
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    *,
    check_start: bool = False,
    check_end: bool = False,
) -> gf.Spine:
    """The port-ended spine of one route.

    A port end is the port itself. A bare `(x, y, angle)` end is a virtual port
    carrying the route's profile: `cross_section`, else the other end's. So is
    a port the polyline does not reach: the route is drawn where
    the polyline goes, and is not recorded as joining a port it does not touch.

    With `check_start` or `check_end`, a route on a non-electrical profile that
    touches that port but leaves it more than `_HEADING_TOLERANCE` radians away
    from the direction the port faces raises: a waveguide cannot turn inside
    the port, so the two would only meet at a corner. A wire can leave a pad on
    any side.
    """
    from gdsfactory._materializers import _END_TOLERANCE, _heading, _is_port

    points = np.asarray(points, dtype=np.float64)
    profile = cross_section
    if profile is None:
        profile = next(
            (port.cross_section for port in (port1, port2) if _is_port(port)), None
        )

    # When caller `waypoints` run from `port2` to `port1` (reversed), align the
    # ends with the polyline so connectivity is still recorded.
    if _is_port(port1) and _is_port(port2):
        c1 = np.asarray(port1.center, dtype=np.float64)
        c2 = np.asarray(port2.center, dtype=np.float64)
        d_fwd = float(np.hypot(*(c1 - points[0]))) + float(np.hypot(*(c2 - points[-1])))
        d_rev = float(np.hypot(*(c2 - points[0]))) + float(np.hypot(*(c1 - points[-1])))
        if d_rev + 1e-6 < d_fwd:
            port1, port2 = port2, port1
            check_start, check_end = check_end, check_start

    # Unlike the cardinal Manhattan kernel, a caller's waypoints can be
    # oblique. Compare the actual end leg to the port without snapping it.
    check_heading = (
        (check_start or check_end)
        and profile is not None
        and gf.get_cross_section(profile).domain != "electrical"
    )

    def end(
        port: gf.Port | SimpleNamespace | _Anchor,
        outward: np.ndarray,
        check: bool,
    ) -> gf.Port | gf.cross_section.CrossSectionSpec | None:
        if not _is_port(port):
            return profile
        center = np.asarray(port.center, dtype=np.float64)
        if float(np.hypot(*(center - outward[0]))) > _END_TOLERANCE:
            return port.cross_section
        if not check or not check_heading or len(outward) < 2:
            return port
        leg = outward[1] - outward[0]
        if leg.any():
            delta = math.remainder(_heading(leg) - port.orientation, 360)
            if abs(math.radians(delta)) > _HEADING_TOLERANCE:
                x, y = center
                raise ValueError(
                    f"the route touches port {port.name!r} at ({x:g}, {y:g}), "
                    f"but the port faces {port.orientation:g} degrees"
                )
        return port

    return gf.Spine(
        points, end(port1, points, check_start), end(port2, points[::-1], check_end)
    )


def _check_bend_domain(sample: gf.Component, required: str | None) -> None:
    if required in (None, "unspecified"):
        return
    if not any(port.domain in ("unspecified", required) for port in sample.ports):
        raise ValueError(f"0 {required!r} ports")


def _resolve_bend_hands(
    port: gf.Port | SimpleNamespace,
    straight: gt.ComponentSpecOrComponent,
    bend: _Bend,
    radius: float,
    cross_section: gt.CrossSectionSpec | None,
) -> _BendHands:
    """Measure both local hands of the specialized `_default_cells` result."""
    left, right = _bend_pair(bend)
    hands = _BendHands(
        cast("gt.ComponentFactory", straight),
        cast("gt.ComponentFactory | gf.Component", left),
        cast("gt.ComponentFactory | gf.Component | None", right),
        radius,
        getattr(port, "cross_section", cross_section),
    )
    required = getattr(port, "domain", None)
    _check_bend_domain(hands.left.cell, required)
    if hands.right is not hands.left:
        _check_bend_domain(hands.right.cell, required)
    return hands


def _check_config_domain(
    port: gf.Port | SimpleNamespace, bend: _Bend | None, radius: float
) -> None:
    """An opaque config keeps the legacy domain check but plans with `radius`."""
    from gdsfactory._routes import _bend_at

    required = getattr(port, "domain", None)
    if required in (None, "unspecified"):
        return
    for spec in bend if isinstance(bend, tuple) else (bend,):
        sample = _bend_at(_factory(spec, "bend_euler"), radius)
        _check_bend_domain(sample, required)


def _sits_on(
    point: np.ndarray | Sequence[float], port: gf.Port | SimpleNamespace | _Anchor
) -> bool:
    from gdsfactory._materializers import _END_TOLERANCE

    x, y = port[:2] if isinstance(port, tuple) else port.center
    return float(np.hypot(point[0] - x, point[1] - y)) <= _END_TOLERANCE


def _through_waypoints(
    waypoints: np.ndarray | Sequence[tuple[float, float]],
    port1: gf.Port | SimpleNamespace | _Anchor,
    port2: gf.Port | SimpleNamespace | _Anchor,
    radius: float,
) -> np.ndarray:
    """The polyline through `waypoints` with each end joined to its port.

    The ports may be the ends of `waypoints` already, in either order.
    """
    from .route_bundle import _join_ends

    points = np.asarray(waypoints, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"waypoints must have shape (N, 2), got {points.shape}")
    forward = _sits_on(points[0], port1) or _sits_on(points[-1], port2)
    if not forward and (_sits_on(points[0], port2) or _sits_on(points[-1], port1)):
        port1, port2 = port2, port1
    start, end = (
        SimpleNamespace(center=port[:2], orientation=port[2])
        if isinstance(port, tuple)
        else port
        for port in (port1, port2)
    )
    return _join_ends(points, start, end, radius)


def _auto_taper_ends(
    tapers: list[gf.Component | None],
    port1: gf.Port,
    port2: gf.Port,
    waypoints: np.ndarray | Sequence[tuple[float, float]] | None,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> tuple[gf.Port, gf.Port, list[tuple[float, float]] | None]:
    """Both route ends tapered to `cross_section`, as gdsfactory9's `auto_taper`.

    A port whose width differs from the route's takes a taper
    (`add_auto_tapers`) and the route starts at the taper's far port. An end
    of the caller's `waypoints` that sits on a tapered port moves there too.
    """
    from gdsfactory._materializers import _is_port

    from .auto_taper import _attach, _auto_taper_cells

    points = None if waypoints is None else [(float(x), float(y)) for x, y in waypoints]
    ends = []
    for port in (port1, port2):
        cell = (
            _auto_taper_cells([port], cross_section)[0][1] if _is_port(port) else None
        )
        tapers.append(cell)
        # Use the real cell's pose, but don't connect it on the destination
        # until the entire path is known to fit.
        tapered = port if cell is None else _attach(gf.Component(), port, cell)
        ends.append(tapered)
        if points and tapered is not port:
            x, y = tapered.center
            for index in {0, len(points) - 1}:
                if _sits_on(points[index], port):
                    points[index] = (float(x), float(y))
    return ends[0], ends[1], points


def _plan_builtin(
    spines: list[gf.Spine],
    straight: gt.ComponentSpecOrComponent,
    bend: _Bend,
    radius: float,
    cross_section: gt.CrossSectionSpec | None,
    hands: _BendHands | None = None,
) -> list[_Placements]:
    """Plan the route through the materializer's bend-and-straight pass.

    A **built** bend travels as the cell itself (`fixed_bend`), so the
    materializer places exactly the cell the planner measured instead of
    rebuilding its reference at the route's `radius`. A factory travels
    live, without the reference round-trip a serializable config needs.
    """
    import json

    from gdsfactory._materializers import _plan_runs

    left, right = _bend_pair(bend)

    def spec(factory: object) -> str | gt.ComponentFactory | None:
        if factory is None:
            return None
        if callable(factory):
            return cast("gt.ComponentFactory", factory)
        return json.dumps(_param(factory))

    return _plan_runs(
        spines,
        straight=spec(straight),
        bend=None if isinstance(left, gf.Component) else spec(left),
        bend_right=None
        if right is None or isinstance(right, gf.Component)
        else spec(right),
        route_profile=gf.get_cross_section(cross_section)
        if cross_section is not None
        else None,
        radius=radius,
        hands=hands,
        fixed_bend=left if isinstance(left, gf.Component) else None,
        fixed_bend_right=right if isinstance(right, gf.Component) else None,
    )


@mirrors(
    "gdsfactory.routing.route_single",
    alternative={"layer": "cross_section"},
    removed={
        "allow_width_mismatch": "gdsfactory10 pairs ports by geometry \u2014 it does not enforce width matching",
        "layer_transitions": "gdsfactory10 has no layer-transition model",
        "on_collision": "gdsfactory10 routes do not collision-check",
        "on_error": "gdsfactory10 routes place or raise \u2014 there is no error policy",
        "on_placer_error": "gdsfactory10 routes place or raise \u2014 there is no placer callback",
        "port_type": "a route's port type is its cross-section's domain",
        "route_width": "the route width comes from the cross-section",
    },
    type_divergence={
        "return": "gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's ManhattanRoute",
    },
    adds=("config",),
)
def route_single(
    component: Component,
    port1: Port,
    port2: Port,
    *,
    config: Annotated[dict[str, object] | None, MirrorAdded] = None,
    bend: ComponentSpec | None = None,
    straight: ComponentSpec | None = None,
    cross_section: CrossSectionSpec | None = None,
    radius: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    waypoints: WayPoints | None = None,
    steps: Sequence[dict[str, float]] | None = None,
    auto_taper: bool = True,
) -> Annotated[
    PlacedRoute,
    MirrorTypeDivergence(
        "gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's ManhattanRoute"
    ),
]:
    """Legacy · gdsfactory9. Place one bends-and-straights route between two ports, as `gf.routing.route_single`.

    The Manhattan backbone uses the bend's ordered port distances, retaining
    kfactory's `place_manhattan` for equal arms. It is materialized with the
    same passes as `gdsfactory.route`. With no `config`, a `BendsAndStraights` is built from `bend`,
    `straight`, `cross_section` and `radius` (at least the profile minimum by default); a
    `None` bend/straight resolves to `bend_euler`/`straight`. `waypoints` are
    the points between the ports, as gdsfactory9's; the ports may be its ends.
    `steps` are lowered to them. With `auto_taper` and a `cross_section`, a port whose width
    differs from the route's takes a taper first (`add_auto_tapers`), and the
    route starts at the taper's far end. An optical route whose first or last
    leg leaves its port more than 0.001 radians off the port orientation raises
    `ValueError`. Returns the spine.

    Args:
        component: to place the route into.
        port1: start port.
        port2: end port.
        config: [adds] Optional gdsfactory10 route materializer configuration.
        bend: bend spec.
        straight: straight spec.
        cross_section: spec.
        radius: bend radius in um. If None, use a pre-built bend's radius or
            10 um raised to the cross-section's minimum if necessary.
        start_straight_length: length of starting straight.
        end_straight_length: length of end straight.
        waypoints: optional list of points to pass through.
        steps: optional list of steps, each a dict of `x`, `y`, `dx`, `dy`. Mutually exclusive with waypoints.
        auto_taper: add auto tapers.

    gdsfactory9 Args:
        layer: [alternative -> cross_section] Use `cross_section` instead (layer spec.).
        allow_width_mismatch: [removed] gdsfactory10 pairs ports by geometry — it does not enforce width matching.
        layer_transitions: [removed] gdsfactory10 has no layer-transition model.
        on_collision: [removed] gdsfactory10 routes do not collision-check.
        on_error: [removed] gdsfactory10 routes place or raise — there is no error policy.
        on_placer_error: [removed] gdsfactory10 routes place or raise — there is no placer callback.
        port_type: [removed] a route's port type is its cross-section's domain.
        route_width: [removed] the route width comes from the cross-section.

    Returns:
        [type_divergence: gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's ManhattanRoute] Result of type `Route`.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.Component()
        s1 = c << gf.components.straight(length=5)
        s2 = c << gf.components.straight(length=5)
        s2.move((40, 20))
        gf.routing.route_single(c, s1.ports["o2"], s2.ports["o1"])
        c.plot()
        ```
    """
    if isinstance(cross_section, str):
        cross_section = gf.get_cross_section(cross_section)
    if radius is None:
        profile = (
            cross_section
            if cross_section is not None
            else getattr(port1, "cross_section", None)
        )
        radius = _default_radius(profile, _bend_radius(bend))
    resolved_bend = bend
    resolved_straight = straight
    if config is None:
        resolved_bend, resolved_straight = _default_cells(
            cross_section, radius, bend, straight
        )
        _require_bend_radius(cross_section, radius, resolved_bend)
    else:
        _check_config_domain(port1, resolved_bend, radius)
    if steps and waypoints is not None:
        raise ValueError("Provide only one of steps or waypoints")
    original = port1, port2
    tapers: list[gf.Component | None] = []
    if auto_taper and cross_section is not None:
        port1, port2, waypoints = _auto_taper_ends(
            tapers, port1, port2, waypoints, cross_section
        )
    if steps:
        from .route_bundle import _steps_waypoints

        interior = _steps_waypoints(steps, None, port1, port2)
        assert interior is not None  # non-empty steps always produce a path
        waypoints = [tuple(port1.center), *interior, tuple(port2.center)]
    hands = None
    if config is None:
        # Measure after tapering: the new start port supplies the frame.
        assert resolved_straight is not None and resolved_bend is not None
        hands = _resolve_bend_hands(
            port1, resolved_straight, resolved_bend, radius, cross_section
        )
    if waypoints is not None and len(waypoints):
        arm = radius
        if hands is not None:
            arm = max(*hands.left.arms, *hands.right.arms)
        spine = _without_collinear(_through_waypoints(waypoints, port1, port2, arm))
    else:
        left = right = (radius, radius)
        if hands is not None:
            mirror = getattr(port1, "mirror", False)
            left, right = (
                hands.for_turn(90, mirror).arms,
                hands.for_turn(-90, mirror).arms,
            )
        if left == right and left[0] == left[1]:
            spine = route_manhattan(
                port1, port2, left[0], start_straight_length, end_straight_length
            )
        else:
            spine = np.asarray(
                _plan_handed(
                    port1,
                    port2,
                    left,
                    right,
                    start_straight_length,
                    end_straight_length,
                ),
                dtype=np.float64,
            )
    from gdsfactory._materializers import _place_run

    from .auto_taper import _attach
    from .route_bundle import Route

    routed = _spine_between(
        port1, port2, spine, cross_section, check_start=True, check_end=True
    )
    pieces = []
    if config is None and routed.length >= 5e-4:
        assert resolved_straight is not None and resolved_bend is not None
        (pieces,) = _plan_builtin(
            [routed], resolved_straight, resolved_bend, radius, cross_section, hands
        )
    if any(taper is not None for taper in tapers):
        port1, port2 = (
            _attach(component, port, cell)
            for port, cell in zip(original, tapers, strict=True)
        )
        # The planned taper ends were checked before either cell was placed.
        routed = _spine_between(port1, port2, spine, cross_section)
    if config is None:
        placed = _place_run(component, routed, pieces)
    else:
        before = len(list(component.insts))
        gf.route(component, routed, config)
        placed = list(component.insts)[before:]
    return Route(
        routed,
        instances=tuple(placed),
        layer=getattr(port1, "layer", None),
        width=getattr(port1, "width", None),
        n_bend90=sum(1 for instance in placed if "bend" in instance.cell.name),
    )


@mirrors(
    "gdsfactory.routing.route_single_electrical",
    adds=("radius",),
)
def route_single_electrical(
    component: Component,
    port1: Port,
    port2: Port,
    *,
    layer: LayerSpec | None = None,
    width: float | None = None,
    cross_section: CrossSectionSpec | None = None,
    start_straight_length: float | None = 0.0,
    end_straight_length: float | None = 0.0,
    radius: Annotated[float, MirrorAdded] = 0.0,
) -> PlacedRoute:
    """Legacy · gdsfactory9. Place one metal route between two ports, as `gf.routing.route_single_electrical`.

    A mitered polygon swept along the backbone, matching
    kfactory's `place_single_wire`: the profile is a rect of `width` on `layer`.
    The first designated core of `cross_section` supplies `layer` and `width` when they are
    not given, and `cross_section` then defaults to "metal_routing"; `layer` is a
    resolved `(layer, datatype)` pair. Returns the routed `Spine`.

    Args:
        component: The cell to place the route in.
        port1: The first port.
        port2: The second port.
        layer: The layer of the route.
        width: The width of the route.
        cross_section: The cross section of the route.
        start_straight_length: The length of the straight at the start of the route.
        end_straight_length: The length of the straight at the end of the route.
        radius: [adds] Bend radius in um.

    Returns:
        Result of type `Route`.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.Component()
        p1 = c << gf.components.pad()
        p2 = c << gf.components.pad()
        p2.move((200, 150))
        gf.routing.route_single_electrical(c, p1.ports["e3"], p2.ports["e1"], width=10, layer=(49, 0))
        c.plot()
        ```
    """
    if cross_section is None and (layer is None or width is None):
        cross_section = "metal_routing"
    if cross_section is not None:
        xs = gf.get_cross_section(cross_section)
        if layer is None:
            layer = xs.layer
        if width is None:
            width = xs.width
    spine = _electrical_spine(
        port1, port2, width, start_straight_length or 0.0, end_straight_length or 0.0
    )
    gf.extrude(component, gf.rect(layer, width), spine, ports=None)
    component.record_route_connect(port1, port2)
    from .route_bundle import _route

    return _route(port1, port2, spine, layer=layer, width=width)


def _electrical_spine(
    port1: gf.Port,
    port2: gf.Port,
    width: float,
    start_straight_length: float,
    end_straight_length: float,
) -> np.ndarray:
    """kfactory's electrical backbone: `route_smart` with no bend radius."""
    routers = route_smart(
        [_trans_of(port1)],
        [_trans_of(port2)],
        widths=[_dbu(width)],
        bend90_radius=0,
        separation=0,
        starts=[_dbu(start_straight_length)],
        ends=[_dbu(end_straight_length)],
    )
    return np.asarray(
        [(_um(x), _um(y)) for x, y in routers[0].start.pts], dtype=np.float64
    )
