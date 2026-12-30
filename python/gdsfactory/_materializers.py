"""Rule-based materializer passes over a work-list of spines.

These are the passes a project declares a `@gdsfactory.materializer` from:
recognise a pattern on a spine, place a thing (a reference or polygons), split,
and hand the rest on.

WHY THIS FILE EXISTS
--------------------
A *materializer* is the piece that takes the abstract route a designer asks for
and turns it into actual placed cells (bends, straights, ...). In the
gdsfactory world this is often a solver/optimizer. The view we are exploring
here is simpler and more predictable: a materializer is just a **plain
function** that, given

  * the **spine** the route must follow, and
  * some **fixed cells** to place (a bend, a straight, ...),

places those cells in a sensible, rule-based way -- no optimization.

A **spine** is a polyline in microns plus the two **ports** the route joins; a span's cross-section is its start port's. Its interior
vertices are its **corners** (two consecutive segments meeting at some angle).
A **cell** is just a component
whose ports each name their cross-section, so a placed cell tells us which
cross-section its neighbours must meet.

MATERIALIZATION AS A WORK-LIST
------------------------------
The paradigm here is a *greedy decomposition* of the spine. Each pass:

  1. recognises a pattern in the spines it is given,
  2. claims (places cells for) the parts it recognises, and
  3. returns the rest as a new list of spines.

Bends go first because they are the constrained cells: a bend decides where the
straights on either side must start and stop. What comes back from the bend
pass is therefore geometrically straight -- but its two ends may sit on
different cross-sections, which is a *later* pass's problem (a taper, a via,
...). The two axes -- geometry (corner vs. straight) and cross-section
(uniform vs. transition) -- are independent, and each pass is a filter over
them.

HOW TO USE IT
-------------
    import gdsfactory as gf
    from gdsfactory._materializers import place_bends_at_corners, place_straights

    @gf.materializer(domain="optical", bend=10)
    def strip_route(c, spines):
        turn = gf.components.bend_euler(radius=10)
        runs = place_bends_at_corners(c, spines, turn)
        return place_straights(c, runs, gf.components.straight)

    # Given a destination c and ordered strip port pairs:
    spines = gf.plan.manhattan(pairs, properties=strip_route.properties)
    strip_route(c, spines)
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Iterable, Sequence
from copy import copy
from dataclasses import dataclass, field
from hashlib import md5
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing

import gdsfactory as gf
from gdsfactory import _gdsf
from gdsfactory._planning import ErrorSpine
from gdsfactory._resolve import _resolve_pcell
from gdsfactory._routes import (
    _declared_radius,
    _default_radius,
    _Placements,
    _plan_bends,
)

if TYPE_CHECKING:
    from typing import Protocol

    from typing_extensions import TypeIs

    import gdsfactory.typings as gt
    from gdsfactory._routes import _BendHands

    class _HasSpine(Protocol):
        @property
        def spine(self) -> Spine: ...

    class _Pass(Protocol):
        def __call__[E: ErrorSpine](
            self, component: gf.Component, spines: Spine | E | Sequence[Spine | E]
        ) -> list[Spine | E]: ...


__all__ = [
    "Route",
    "Spine",
    "link",
    "UnplacedError",
    "chain",
    "measure_bend",
    "place",
    "place_all",
    "run_atomic",
    "require_placed",
    "plot_spines",
    "place_crossings",
    "place_sbends",
    "place_bends_at_corners",
    "place_bends",
    "place_straights",
    "place_tapers",
    "place_extrude",
    "place_taper_polygon",
]

# Anything smaller than this is treated as zero when checking for parallel or
# perpendicular lines, or for a zero-length leftover. Coordinates are in
# microns, so 1e-9 is far below any real feature size while still absorbing
# floating-point round-off.
_EPS = 1e-9


# ---------------------------------------------------------------------------
# The spine
# ---------------------------------------------------------------------------


def _is_port(end: object) -> TypeIs[gf.Port]:
    """Whether a spine end is a port (it has a position and a profile)."""
    return hasattr(end, "center") and hasattr(end, "cross_section")


def _is_free_port(port: gf.Port) -> bool:
    """Whether `port` is a free `gf.Port` (no owning component or cell)."""
    return bool(getattr(port, "is_free", False))


def _heading(vector: np.ndarray) -> float:
    """The direction of `vector` in degrees."""
    return math.degrees(math.atan2(float(vector[1]), float(vector[0])))


def _end_port(
    end: gf.Port | gt.CrossSectionSpec | None,
    points: np.ndarray,
    at_start: bool,
    *,
    mirror: bool = False,
) -> gf.Port:
    """A spine end as a port: a port as given, or a cross-section as a free
    `gf.Port` at the endpoint, facing out of the spine along its end leg."""
    if _is_port(end):
        return end
    from gdsfactory._resolve import _as_cross_section

    if at_start:
        point, leg = points[0], points[0] - points[1]
    else:
        point, leg = points[-1], points[-1] - points[-2]
    if not leg.any():
        leg = np.array([-1.0, 0.0]) if at_start else np.array([1.0, 0.0])
    # A port faces out of the device it belongs to, towards the route: the
    # start end faces along the first leg, the end end against the last one.
    return gf.Port(
        center=(float(point[0]), float(point[1])),
        orientation=_heading(-leg) % 360.0,
        cross_section=_as_cross_section(end),
        mirror=mirror,
    )


# How far a spine end's port may sit from the spine's endpoint, in microns: a
# placed port is on the 1 nm grid and a computed endpoint may round either way.
_END_TOLERANCE = 2e-3


@dataclass(eq=False)
class Spine:
    """A route the materializer must cover.

    ``points`` is an ``(N, 2)`` polyline. ``start`` and ``end`` are the
    **ports** it joins: a placed cell's port, an interface port, or a free
    ``gf.Port`` (a junction, a cut without a cell, or an end whose profile is
    all that is known). A spine stores no cross-section: a span's profile is
    ``spine.start.cross_section``. A cross-section given as an end is shorthand
    for a free ``gf.Port`` at that endpoint.

    The two profiles may differ: a spine whose ends disagree is (by convention)
    a *transition* -- one cell that changes cross-section along its length --
    and a pass that only knows how to place uniform cells (a plain bend) should
    leave it alone rather than guess where the change happens.

    A spine owns a read-only copy of ``points``. The endpoint check below runs
    once, at construction; writing to the caller's array or to
    ``spine.points`` afterwards could otherwise move an endpoint away from its
    port without anything noticing. To change a spine, build a new one from
    an edited copy, which runs the check again::

        points = spine.points.copy()
        points[1:3, 0] = 30.0
        edited = dataclasses.replace(spine, points=points)
    """

    points: np.ndarray
    start: gf.Port
    end: gf.Port
    # Whether the caller gave a profile, carried by `dataclasses.replace` so an
    # edited copy of a profile-less spine stays profile-less. None until
    # __post_init__ reads it off the constructor's `start`.
    _has_start_profile: bool | None = field(default=None, repr=False)

    if TYPE_CHECKING:
        # Construction also accepts array-like points and profile shorthand;
        # __post_init__ normalizes these to an array and two concrete ports.
        def __init__(
            self,
            points: np.typing.ArrayLike,
            start: gf.Port | gt.CrossSectionSpec | None,
            end: gf.Port | gt.CrossSectionSpec | None,
        ) -> None: ...

    def __post_init__(self) -> None:
        points = np.array(self.points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 1:
            raise ValueError("spine.points must be an (N, 2) array of points, N >= 1")
        if len(points) == 1:
            # A route between two coincident ports: a spine of no length.
            points = np.vstack([points, points])
        points.flags.writeable = False
        # Raw points with no profile get synthetic strip ports for linking.
        # That fallback must not impose strip's minimum on a custom bend, so a
        # spine remembers whether its caller gave a profile. `replace` passes
        # that answer back and re-passes a port instead of a profile, so only a
        # spine that has not answered yet reads it off `start`.
        if self._has_start_profile is None:
            self._has_start_profile = self.start is not None
        self.points = points
        # A profile-only start has no frame. The terminal at the far end
        # faces against travel, so use the opposite hand when it is known.
        infer = not _is_port(self.start) and _is_port(self.end)
        self.start = _end_port(
            self.start,
            points,
            at_start=True,
            mirror=infer
            and not self.end.mirror
            and self.end.cross_section.is_asymmetric(),
        )
        self.end = _end_port(self.end, points, at_start=False)
        for name, port, point in (
            ("start", self.start, points[0]),
            ("end", self.end, points[-1]),
        ):
            center = np.asarray(port.center, dtype=float)
            if float(np.hypot(*(center - point))) > _END_TOLERANCE:
                raise ValueError(
                    f"the spine's {name} port is at {tuple(center.tolist())}, "
                    f"not at its endpoint {tuple(point.tolist())}"
                )

    @property
    def _radius_profile(self) -> gf.CrossSection | None:
        return self.start.cross_section if self._has_start_profile else None

    @property
    def length(self) -> float:
        """The polyline's length, in microns."""
        return float(np.sum(np.hypot(*np.diff(self.points, axis=0).T)))

    @property
    def uniform(self) -> bool:
        """Whether both ends carry the same cross-section (not a transition)."""
        return self.start.cross_section == self.end.cross_section

    @property
    def _reflection(self) -> bool | None:
        """Required placement reflection, or None for an unconstrained turn.

        A placed bend's output port carries the same hand into the next run.
        Profile-only ends and free cuts do not constrain the opposite end.
        """
        if not self.start.cross_section.is_asymmetric() or not self.uniform:
            return None
        if (
            not _is_free_port(self.start)
            and not _is_free_port(self.end)
            and self.start.mirror == self.end.mirror
        ):
            raise ValueError("incompatible handedness at asymmetric route terminals")
        return self.start.mirror

    @property
    def _transition_reflection(self) -> bool | None:
        """Required placement reflection for a transition span, or None."""
        start_asym = self.start.cross_section.is_asymmetric()
        end_asym = self.end.cross_section.is_asymmetric()
        if not start_asym and not end_asym:
            return None
        if (
            start_asym
            and end_asym
            and not _is_free_port(self.start)
            and not _is_free_port(self.end)
            and self.start.mirror == self.end.mirror
        ):
            raise ValueError("incompatible handedness at asymmetric route terminals")
        if start_asym and not _is_free_port(self.start):
            return self.start.mirror
        if end_asym and not _is_free_port(self.end):
            return not self.end.mirror
        return self.start.mirror if start_asym else not self.end.mirror

    def to_dict(self) -> dict[str, object]:
        return {
            "points": self.points,
            "start": self.start,
            "end": self.end,
        }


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
    `length` is the sharp polyline length in microns; `physical_length` is the
    placed path length in microns (or `None` when unknown); `route_length` is
    the length gdsfactory9's route reports. `instances` and `n_bend90` are what
    was placed.
    """

    spine: Spine
    instances: tuple[_gdsf.Instance, ...] = ()
    n_bend90: int = 0
    # The layer and width `route_length` is measured on (kfactory's rule).
    layer: gt.LayerSpec | None = None
    width: float | None = None
    # An explicit `route_length` (an all-angle or Dubins route, µm).
    _length: float | None = field(default=None, repr=False)
    # Polygon spans contribute without instances. A crossing contributes
    # only the arm traversed by this route, not the entire cell.
    _swept: float | None = field(default=0.0, repr=False)
    _through: dict[int, float] = field(default_factory=dict, repr=False)

    @property
    def points(self) -> np.ndarray:
        """The spine's points: an `(N, 2)` read-only array, in microns."""
        return self.spine.points

    @property
    def start(self) -> _gdsf.Port:
        return self.spine.start

    @property
    def end(self) -> _gdsf.Port:
        return self.spine.end

    @property
    def length(self) -> float:
        """The spine's sharp polyline length, in microns."""
        return self.spine.length

    @property
    def physical_length(self) -> float | None:
        """Placed path length in µm, or None if a contribution is unknown."""
        if self._length is not None:
            return float(self._length)
        if self._swept is None:
            return None
        if not self.instances and not self._swept:
            return 0.0 if self.length < 5e-4 else None
        total = self._swept
        for i, instance in enumerate(self.instances):
            if i in self._through:
                total += self._through[i]
                continue
            if instance.array[:2] != (1, 1):
                return None  # No traversal order is defined for an array.
            value = instance.cell.info.get("length")
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                return None
            total += float(value) * instance.magnification
        return total

    @property
    def uniform(self) -> bool:
        return self.spine.uniform

    def to_dict(self) -> dict[str, object]:
        return self.spine.to_dict()

    @property
    def backbone(self) -> np.typing.NDArray[np.float64]:
        """The spine's points, as gdsfactory9's `route.backbone`."""
        return self.points

    @property
    def start_port(self) -> _gdsf.Port:
        return self.start

    @property
    def end_port(self) -> _gdsf.Port:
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


def _placed_hint(value: object) -> str:
    """Why `value` is not a spine, naming a placed route's `.spine`."""
    if isinstance(getattr(value, "spine", None), Spine):
        return (
            f"a {type(value).__name__} is already placed; pass its `.spine` "
            "to place the same polyline again"
        )
    return f"got {type(value).__name__}"


def _partition[E: ErrorSpine](
    spines: Spine | E | Iterable[Spine | E],
) -> tuple[list[Spine], list[E]]:
    """Keep failed pairs out of every geometry pass, including PDK code."""
    if isinstance(spines, Spine):
        return [spines], []
    if isinstance(spines, ErrorSpine):
        return [], [cast("E", spines)]
    if not isinstance(spines, Iterable) or isinstance(
        getattr(spines, "spine", None), Spine
    ):
        raise TypeError(
            f"expected a gf.Spine or a list of them: {_placed_hint(spines)}"
        )
    work: list[Spine] = []
    errors: list[E] = []
    for one in spines:
        if isinstance(one, Spine):
            work.append(one)
        elif isinstance(one, ErrorSpine):
            errors.append(one)
        else:
            raise TypeError(
                f"expected a gf.Spine or a list of them: {_placed_hint(one)}"
            )
    return work, errors


def _checked_batch(
    spines: Spine | ErrorSpine | Sequence[Spine | ErrorSpine],
) -> list[Spine]:
    """Report all failed input slots before a pass can draw or link anything."""
    work, errors = _partition(spines)
    if errors:
        batch = [spines] if isinstance(spines, (Spine, ErrorSpine)) else spines
        lines = "\n".join(
            f"  - pair {i}: {one.message}"
            for i, one in enumerate(batch)
            if isinstance(one, ErrorSpine)
        )
        raise UnplacedError(f"{len(errors)} pair(s) could not be planned:\n{lines}")
    return work


# ---------------------------------------------------------------------------
# Links: the connectivity a pass records
# ---------------------------------------------------------------------------


class _Group:
    """The real ports joined to a set of free `gf.Port`s on one component.

    Invariant: `reals` holds at most one port owned by the component (plus any
    foreign ports that have not connected to anything yet). As soon as a second
    distinct owned port reaches the group, `record_route_connect` joins them
    and `reals` collapses to that one owned representative.
    """

    __slots__ = ("parent", "reals")

    def __init__(self) -> None:
        self.parent = None
        self.reals = []


@dataclass
class _Trace:
    """Work attributed to one input slot during a checked pass.

    Keep scratch IDs, not live references: an Instance owns its parent and
    would keep the weakly keyed scratch component alive.
    """

    cells: dict[int, float | None] = field(default_factory=dict)
    swept: float = 0.0
    ambiguous: bool = False


class _LinkState:
    """Per-component free-port union-find and link counter."""

    __slots__ = ("groups", "links", "capture", "recorded", "traces")

    def __init__(self) -> None:
        self.groups: dict[object, _Group] = {}
        self.links: int = 0
        self.capture: bool = False
        self.traces: dict[Spine, _Trace] = {}
        self.recorded: list[tuple[gf.Port, gf.Port]] = []

    def group(self, port: gf.Port) -> _Group:
        group = self.groups.get(port)
        if group is None:
            group = _Group()
            self.groups[port] = group
        root = group
        while root.parent is not None:
            root = root.parent
        if root is not group:
            self.groups[port] = root
        return root


# Per-component link state: keyed weakly by Component so reusing a Spine or
# free gf.Port across components never leaks groups, nested gf.route calls on
# child components do not affect the parent's fallback detection, and state is
# freed with the component.
_link_states: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _link_state(component: gf.Component) -> _LinkState:
    state = _link_states.get(component)
    if state is None:
        state = _LinkState()
        _link_states[component] = state
    return state


def _claim(
    component: gf.Component,
    spine: Spine,
    instance: gf.Instance,
    through: float | None = None,
) -> None:
    trace = _link_state(component).traces.get(spine)
    if trace is not None:
        trace.cells[instance.instance] = through


def _links_on(component: gf.Component) -> int:
    """How many links have been recorded on `component` so far."""
    state = _link_states.get(component)
    return 0 if state is None else state.links


def link(component: gf.Component, a: gf.Port, b: gf.Port) -> None:
    """Record that spine ends `a` and `b` are joined.

    A pass calls it for every join it makes: a span's start to the entry port
    of the cell it placed there, the cell's exit port to the span's end, or the
    two ends of a polygon sweep or a zero-length piece. Two owned ports are
    recorded at once (`Component.record_route_connect`, which ignores a foreign
    port). A link through a free `gf.Port` (`port.is_free`) waits until it
    reaches a real port owned by `component` on both sides, then joins those
    two.
    """
    state = _link_state(component)
    state.links += 1
    if state.capture:
        state.recorded.append((a, b))
        return  # Replay once on the destination, after all validation.
    a_free, b_free = _is_free_port(a), _is_free_port(b)
    if not a_free and not b_free:
        component.record_route_connect(a, b)
        return
    if a_free and b_free:
        first, second = state.group(a), state.group(b)
        if first is second:
            return
        connected = None
        for r1 in reversed(first.reals):
            for r2 in reversed(second.reals):
                if component.record_route_connect(r1, r2):
                    connected = r2
                    break
            if connected is not None:
                break
        second.parent = first
        if connected is not None:
            first.reals = [connected]
        else:
            first.reals.extend(second.reals)
        second.reals = []
        return
    free, real = (a, b) if a_free else (b, a)
    group = state.group(free)
    for existing in reversed(group.reals):
        if component.record_route_connect(existing, real):
            group.reals = [real]
            return
    group.reals.append(real)


# ---------------------------------------------------------------------------
# Small geometry helpers
#
# These are deliberately tiny and dependency-free (just ``math`` and numpy):
# a materializer's value is in its *rules*, so the arithmetic under them
# should be obvious and easy to test in isolation.
# ---------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    """A direction vector scaled to length 1.

    We only ever care about the *direction* of a spine segment (where it
    points), never its length -- the lengths are what tell us whether a bend
    even fits, and that is checked elsewhere. Normalizing here means the turn
    handedness and rotation maths below work on pure directions.
    """
    v = np.asarray(v, dtype=float)
    return v / math.hypot(float(v[0]), float(v[1]))


def _direction(angle_deg: float) -> np.ndarray:
    """The unit vector a port's outward ``angle`` (in degrees) points along.

    A port angle in this API is the direction light *leaves* the cell. So a
    port at angle 180 faces the -x direction, a port at 90 faces +y, etc.
    Converting that angle to a unit vector lets us treat a port as an
    infinite tangent line, which is what the corner math needs.
    """
    r = math.radians(angle_deg)
    return np.array([math.cos(r), math.sin(r)])


def _intersection(
    p: np.ndarray, d1: np.ndarray, q: np.ndarray, d2: np.ndarray
) -> np.ndarray:
    """Where the line through ``p`` along ``d1`` meets the one through ``q``
    along ``d2``.

    WHY THIS IS THE KEY IDEA
    ------------------------
    A bend does not "sit on" a corner: its two ports are tangent to the two
    legs *some distance before and after* the corner. If you extend each
    port's tangent line backwards, the two lines meet at the corner the bend
    is actually turning about. That point is the bend's own, intrinsic corner.
    Finding it means we can position the bend without hard-coding anything
    about its radius or shape: we simply make the bend's intrinsic corner
    coincide with the spine's corner.

    This is a standard line-line intersection. ``d1`` and ``d2`` are unit
    direction vectors, so the denominator is ``sin`` of the angle between
    them; when it is ~0 the lines are parallel and there is no corner (which
    means the caller did not pass a bend cell).
    """
    denom = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(denom) < _EPS:
        raise ValueError("the bend's two ports are parallel: not a corner cell")
    # Solve p + t*d1 == q + s*d2 for t (Cramer's rule on the 2x2 system).
    t = ((q[0] - p[0]) * d2[1] - (q[1] - p[1]) * d2[0]) / denom
    return np.asarray(p, dtype=float) + t * np.asarray(d1, dtype=float)


# ---------------------------------------------------------------------------
# The actual placement of one bend
# ---------------------------------------------------------------------------


def _add_ref(
    component: gf.Component,
    cell: gf.Component,
    x: float,
    y: float,
    *,
    angle: float = 0.0,
    reflection: bool = False,
    off_grid: bool = False,
) -> gf.Instance:
    """Place ``cell`` into ``component``, off the grid when asked.

    ``add_ref`` snaps the reference to the 1 nm database grid; `add_ref_off_grid`
    keeps an unrounded transform and marks the component off grid. A
    Manhattan route is on the grid and uses the former. A non-Manhattan one
    (arbitrary angles, fractional joints) uses the latter, so a chain of joints
    rounds once -- at the single flatten before staging -- instead of once per
    reference.
    """
    if off_grid:
        return component.add_ref_off_grid(
            cell, x=x, y=y, angle=angle, reflection=reflection
        )
    return component.add_ref(cell, x=x, y=y, angle=angle, reflection=reflection)


def _bend_transform(
    bend: gf.Component,
    in_port: str,
    out_port: str,
    corner: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[float, float, float, bool]:
    """The transform ``(x, y, angle, reflection)`` that places ``bend`` so it
    turns from ``u`` to ``v`` at ``corner`` -- the whole placement maths,
    without adding anything to a component.

    ``add_ref`` applies its transform in a fixed order -- **mirror about the
    x-axis first, then rotate, then translate** -- so the comments below build
    that transform in that same order.
    """
    # The bend's two ports, in the bend's own local frame.
    pin, pout = bend.ports[in_port], bend.ports[out_port]
    d_in, d_out = _direction(pin.angle), _direction(pout.angle)

    # STEP 1: where does *this* bend turn about, in its own frame?
    # (See `_intersection`: extend the two port tangent lines to their meet.)
    local_corner = _intersection(
        np.asarray(pin.center, float), d_in, np.asarray(pout.center, float), d_out
    )

    # STEP 2: does the bend need mirroring for this corner?
    #
    # A bend is drawn for one handedness (a left turn or a right turn). The
    # spine corner may need the other. Handedness is the sign of the 2D cross
    # product of the travel direction into the corner and the travel direction
    # out of it.
    #
    # A port's *outward* facing is opposite the direction of travel into the
    # bend, so the bend's incoming travel is `-d_in`.
    incoming = -d_in
    local_turn = float(incoming[0] * d_out[1] - incoming[1] * d_out[0])
    global_turn = float(u[0] * v[1] - u[1] * v[0])
    # Different sign -> mirror the bend so its turn matches the spine's.
    reflection = (local_turn > 0) != (global_turn > 0)

    # STEP 3: how much to rotate.
    #
    # After the (optional) mirror, `in_port` faces `pin_angle`. We want it to
    # face *back along the incoming leg*, i.e. along `-u`, so the straight
    # before the corner can meet it head-on. Rotation adds to a port's angle,
    # so the needed angle is the difference.
    pin_angle = pin.angle if not reflection else -pin.angle
    theta = math.degrees(math.atan2(-u[1], -u[0])) - pin_angle

    # Matching the entry tangent alone cannot make a 45° bend turn 90°.
    exit_angle = theta + (-pout.angle if reflection else pout.angle)
    if math.dist(_direction(exit_angle), v) > 1e-6:
        raise ValueError("bend port headings do not match the spine turn")

    # STEP 4: how much to translate.
    #
    # We want the bend's intrinsic corner (local_corner) to land exactly on
    # the spine's corner. `add_ref` mirrors then rotates that local point; once
    # we know where it ends up relative to the reference's origin, the
    # translation is simply the spine corner minus that offset.
    kx, ky = (float(local_corner[0]), float(local_corner[1]))
    if reflection:
        ky = -ky  # mirror about x, matching add_ref's order
    r = math.radians(theta)
    kx, ky = kx * math.cos(r) - ky * math.sin(r), kx * math.sin(r) + ky * math.cos(r)
    return float(corner[0]) - kx, float(corner[1]) - ky, theta, reflection


def _transformed_center(
    local: tuple[float, float],
    x: float,
    y: float,
    angle: float,
    reflection: bool,
    off_grid: bool = False,
) -> np.ndarray:
    """A local port centre under a placement, as ``add_ref`` applies it:
    mirror about x, rotate, then translate, with the origin on the grid (or
    exact, for an off-grid placement).

    The placed port's own cross-section is read straight off the cell, so a
    pass that has not placed the reference can still predict its ports.
    """
    px, py = float(local[0]), float(local[1])
    if reflection:
        py = -py
    ox, oy = (x, y) if off_grid else (gf._snap(x), gf._snap(y))
    r = math.radians(angle)
    return np.array(
        [
            ox + px * math.cos(r) - py * math.sin(r),
            oy + px * math.sin(r) + py * math.cos(r),
        ]
    )


@dataclass
class _Leg:
    """One straight remainder (possibly zero length) and the bend after it."""

    start: np.ndarray
    end: np.ndarray
    bend: tuple[gf.Component, tuple[float, float, float, bool]] | None = None


@dataclass
class _Plan:
    """The bend pass's plan: the legs with the bends that fit, and the corners
    it declines.

    ``declined`` holds corner indices; a corner is a vertex of the spine, so
    0 and ``len(points) - 1`` are its two ends. A corner is declined when its
    bend is below the profile's minimum radius, when a bend's tangent reaches
    past the leg it sits on, or when two bends overlap on a leg they share.
    """

    legs: list[_Leg]
    declined: tuple[int, ...]


def _plan_corners(
    points: np.ndarray,
    bend_for: Callable[[float], tuple[gf.Component, str, str]],
    *,
    only_90: bool,
    off_grid: bool,
    profile: gf.CrossSection | None,
    strict: bool = False,
    reflection: bool | None = None,
) -> _Plan:
    """Plan the bend pass without touching a component.

    The adapter chooses a cell and ordered ports for a signed turn. Each
    transformed port bounds a straight remainder. A corner whose bend does
    not fit is *declined* on its own: the legs its neighbours bound go back
    to their vertices, so the pass places every bend it can and hands back
    only the stretch around the corner it cannot. Keeping placement separate
    lets a terminal materializer preflight the straights and other lanes
    before committing the same bend plan.
    """
    legs = [_Leg(a, b) for a, b in zip(points, points[1:])]
    segments = np.diff(points, axis=0)
    lengths = np.hypot(*segments.T)
    if np.any(lengths < _EPS):
        raise ValueError("spine has a zero-length segment")
    directions = segments / lengths[:, None]
    declined: set[int] = set()
    for i in range(1, len(points) - 1):
        corner = points[i]
        u, v = directions[i - 1], directions[i]

        # Dot product is 1 for a straight-through vertex (a redundant point on
        # a straight run), -1 for a full reversal, and cos(angle) otherwise.
        dot = float(np.dot(u, v))
        if dot > 1.0 - 1e-6:
            continue  # collinear: no turn, so no bend
        if only_90 and abs(dot) > 1e-6:
            # The Manhattan rule only places 90-degree bends; refuse loudly
            # rather than place something wrong.
            raise ValueError(
                f"corner {i} at {tuple(corner)} is not 90 degrees "
                "(only 90-degree corners are handled)"
            )

        # The adapter selects a cell for the signed physical turn. For a
        # reflected run this is the opposite local turn; _bend_transform
        # maps it back onto the original legs.
        angle = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        cross = float(u[0] * v[1] - u[1] * v[0])
        bend, in_port, out_port = bend_for(angle if cross > 0 else -angle)
        # A cached or pre-built bend may have been checked against a
        # different profile. Its tangent length is not its declared radius.
        if profile is not None and profile.radius_min:
            radius = _declared_radius(bend)
            if (
                radius is not None
                and radius < profile.radius_min
                and not bend.settings.get("allow_min_radius_violation", False)
            ):
                if strict:
                    from gdsfactory.cross_section.utils import validate_radius

                    validate_radius(profile, radius)
                declined.add(i)
                continue
        transform = _bend_transform(bend, in_port, out_port, corner, u, v)
        if reflection is not None and transform[3] != reflection:
            # A single fixed bend may not realize this turn on the right side.
            if strict:
                raise ValueError(f"incompatible bend handedness at corner {i}")
            declined.add(i)
            continue
        pin, pout = bend.ports[in_port], bend.ports[out_port]
        legs[i - 1].bend = bend, transform
        legs[i - 1].end = _transformed_center(pin.center, *transform, off_grid)
        legs[i].start = _transformed_center(pout.center, *transform, off_grid)

    declined = {i for i in declined if 0 < i < len(points) - 1}

    def drop(corner: int) -> None:
        """Take the bend at `corner` out; its two legs run vertex to vertex."""
        declined.add(corner)
        legs[corner - 1].bend = None
        legs[corner - 1].end = points[corner]
        legs[corner].start = points[corner]

    for i in sorted(declined):
        drop(i)
    # A leg is valid when the two boundaries project onto it in order:
    # 0 <= t_a <= t_b <= seg_len. Anything else means one bend's tangent
    # reached past this leg, or two bends overlap on it -- the legs are too
    # short for the radius this pass was handed. Drop only the bend that cannot
    # be honoured, so a neighbour that does fit stays placed: an overshoot names
    # its own bend. Dropping a bend relaxes the bounds around it and never
    # tightens another, so the scan restarts after every drop and settles in at
    # most one pass per corner.
    while True:
        changed = False
        for k, leg in enumerate(legs):
            d, seg_len = directions[k], lengths[k]
            t_a = float(np.dot(leg.start - points[k], d))
            t_b = float(np.dot(leg.end - points[k], d))
            if t_a < -_EPS:
                candidates = (k,)
            elif t_b > seg_len + _EPS:
                candidates = (k + 1,)
            elif t_b < t_a - _EPS:
                if strict:
                    # Report what the transformed ports actually consume, not
                    # a nominal radius or a planner's conservative allowance.
                    entry = seg_len - t_b
                    raise ValueError(
                        f"the bend radius does not fit the polyline: "
                        f"leg {k + 1} is {seg_len:g} µm; needs {t_a + entry:g} µm "
                        f"({t_a:g} exit + {entry:g} entry); "
                        f"remaining {t_b - t_a:g} µm"
                    )
                # Both bends claim the leg; the one claiming more cannot be
                # honoured, and the later one goes on a tie.
                candidates = (k, k + 1) if t_a > seg_len - t_b else (k + 1, k)
            else:
                continue
            # The preferred bend may already be out, and its leg then runs from
            # the vertex instead: the other one bounds the violation.
            for victim in candidates:
                if 0 < victim < len(points) - 1 and legs[victim - 1].bend is not None:
                    drop(victim)
                    changed = True
                    break
            if changed:
                break
        if not changed:
            break
    return _Plan(legs, tuple(sorted(declined)))


def _split_at_corners(
    component: gf.Component,
    spine: Spine,
    bend_for: Callable[[float], gf.Component],
    *,
    only_90: bool,
    off_grid: bool,
    in_port: str,
    out_port: str,
) -> list[Spine]:
    """Commit a fitting plan, retaining collinear waypoints between bends.

    A corner the plan declines stays inside the piece handed on, so the
    leftover is the stretch around that corner and not the whole spine.
    """
    points = spine.points
    reflection = spine._reflection
    plan = _plan_corners(
        points,
        lambda turn: (bend_for(-turn if reflection else turn), in_port, out_port),
        only_90=only_90,
        off_grid=off_grid,
        profile=spine._radius_profile,
        reflection=reflection,
    )
    legs = plan.legs

    placed = {}
    for i, leg in enumerate(legs, 1):
        if leg.bend is None:
            continue
        bend, (x, y, theta, reflection) = leg.bend
        placed[i] = _add_ref(
            component, bend, x, y, angle=theta, reflection=reflection, off_grid=off_grid
        )
        _claim(component, spine, placed[i])
    if not placed:
        # No corner fits: hand the spine on as it came, ports and all.
        return [spine]
    leftover: list[Spine] = []
    begin, begin_port = 0, spine.start
    for i in [*placed, len(legs)]:
        end_port = placed[i].ports[in_port] if i in placed else spine.end
        _piece(
            component,
            spine,
            leftover,
            [begin_port.center, *points[begin + 1 : i], end_port.center],
            begin_port,
            end_port,
        )
        if i in placed:
            begin, begin_port = i, placed[i].ports[out_port]
    return leftover


def _piece(
    component: gf.Component,
    parent: Spine,
    leftover: list[Spine],
    points: np.ndarray | list[np.ndarray | tuple[float, float]],
    start: gf.Port,
    end: gf.Port,
) -> None:
    """Hand on the piece of spine from port `start` to port `end`, or link the
    two ports directly when the piece has no length."""
    points = _dedupe(points)
    length = (
        float(np.sum(np.hypot(*np.diff(points, axis=0).T))) if len(points) > 1 else 0.0
    )
    # Shorter than half a grid step is no length: the two ports coincide.
    if length < 5e-4:
        link(component, start, end)
        return
    piece = Spine(points, start, end)
    traces = _link_state(component).traces
    if parent in traces:
        traces[piece] = traces[parent]
    leftover.append(piece)


# ---------------------------------------------------------------------------
# The public tool
# ---------------------------------------------------------------------------


def _handed(
    bend: gf.Component, bend_reflected: gf.Component | None
) -> Callable[[float], gf.Component]:
    """The ``bend_for(turn)`` adapter :func:`_split_at_corners` asks, from one
    or two realized cells.

    With a ``bend_reflected`` -- the same bend built for the opposite
    handedness, e.g. ``bend_euler(angle=-90)`` -- each local turn gets its
    own cell. A mirrored asymmetric run requests the opposite local turn
    before reflection. A single cell can serve both turns only for a
    symmetric profile.
    """
    if bend_reflected is None:
        return lambda turn: bend
    return lambda turn: bend if turn > 0 else bend_reflected


def place_bends_at_corners[E: ErrorSpine](
    component: gf.Component,
    spine: Spine | E | Sequence[Spine | E],
    bend: gf.Component,
    bend_reflected: gf.Component | None = None,
    *,
    off_grid: bool = False,
    in_port: str = "o1",
    out_port: str = "o2",
) -> list[Spine | E]:
    """Place ``bend`` on every 90-degree corner of ``spine``, into ``component``.

    The Manhattan rule: ``bend`` is one *realized* 90-degree cell -- say
    ``demo.bends.bend_euler(radius=10.0)`` -- and a corner that is not 90
    degrees is refused. ``bend_reflected`` is that bend built for the opposite
    handedness (``bend_euler(angle=-90)``): giving it makes the pass place a
    handed cell on each turn, reflecting the whole run for a mirrored
    asymmetric start. Without it a turn requiring the missing hand is
    declined for an asymmetric profile. ``off_grid`` keeps
    the references unrounded (for a route in an off-grid build). See
    :func:`place_bends` for the all-angle version.

    A bend below the spine's minimum radius, too large for its legs, or
    overlapping its neighbour leaves the stretch around that corner as a
    leftover, while every corner that does fit is placed. The pass declines
    what it cannot place.
    """
    # A single Spine and a list of them are both useful: the materializer
    # threads a work-list, but a quick check is nicer with one. Normalise and
    # always return a list, so callers have one shape to reason about.
    batch, errors = _partition(spine)
    adapt = _handed(bend, bend_reflected)
    leftover: list[Spine] = []
    for one in batch:
        leftover.extend(
            _split_at_corners(
                component,
                one,
                adapt,
                only_90=True,
                off_grid=off_grid,
                in_port=in_port,
                out_port=out_port,
            )
        )
    return [*leftover, *errors]


def place_bends[E: ErrorSpine](
    component: gf.Component,
    spine: Spine | E | Sequence[Spine | E],
    bend: Callable[[float], gf.Component],
    *,
    off_grid: bool = False,
    in_port: str = "o1",
    out_port: str = "o2",
) -> list[Spine | E]:
    """Place a bend on every corner of ``spine``, at any angle.

    The non-Manhattan counterpart of :func:`place_bends_at_corners`. ``bend``
    is an *adapter* parametric on the **signed** turn:

        bend(turn_deg) -> Component

    e.g. ``lambda turn: demo.bends.bend_euler(angle=turn, radius=10.0)``, so a
    right turn (-90) normally gets the right-turn cell. On a mirrored
    asymmetric run it gets the reflected left-turn cell. The placement maths is the
    same as for 90 degrees (it only ever needed the two port tangents and the
    corner): the cell is found by extending the two ports' tangent lines and
    rotated to the spine's turn, and the spine is split at its ports.
    ``off_grid`` places the reference unrounded.

    A bend below the spine's minimum radius, too large for its legs, or
    overlapping its neighbour leaves the stretch around that corner as a
    leftover, like the Manhattan pass. Returns the leftover straight spines.
    """
    batch, errors = _partition(spine)
    leftover: list[Spine] = []
    for one in batch:
        leftover.extend(
            _split_at_corners(
                component,
                one,
                bend,
                only_90=False,
                off_grid=off_grid,
                in_port=in_port,
                out_port=out_port,
            )
        )
    return [*leftover, *errors]


# ---------------------------------------------------------------------------
# The straight pass
# ---------------------------------------------------------------------------


def place_straights[E: ErrorSpine](
    component: gf.Component,
    spine: Spine | E | Sequence[Spine | E],
    straight: gt.ComponentFactory,
    *,
    length_param: str = "length",
    cross_section_param: str = "cross_section",
    off_grid: bool = False,
    in_port: str = "o1",
    out_port: str = "o2",
) -> list[Spine | E]:
    """Place ``straight`` on every straight, uniform-cross-section span, into
    ``component``, and return the spans it could not place.

    ``spine`` is a :class:`Spine` (or an iterable of them) and ``straight`` a
    straight *pcell* -- a factory called as
    ``straight(length=<span length>, cross_section=<span cross-section>)`` --
    say ``demo.waveguides.straight``. The two keyword names are configurable so
    a factory that spells them differently still works.

    This is the second pass in the chain: the bend pass has already made every
    span geometrically straight, so the only thing left that a plain straight
    cannot do is change cross-section. A span whose two ends disagree is a
    *transition* (a taper or a via), and is returned untouched for a later
    pass -- that is the whole reason the pass returns leftovers instead of
    placing everything it was handed. A span that is not straight at all is
    declined the same way: it is not this pass's to place.

    Each placed straight is linked between the span's two end ports
    (``in_port`` to the start, ``out_port`` to the end).
    """
    batch, errors = _partition(spine)
    leftover: list[Spine] = []
    for one in batch:
        points = np.asarray(one.points, dtype=float)

        # A plain straight carries one cross-section for its whole length. If
        # the two ends differ this span is a transition, which is a different
        # cell (taper/via); hand it back instead of placing the wrong thing.
        if not one.uniform:
            leftover.append(one)
            continue

        # It must actually be straight: every interior vertex lies on the line
        # from the first point to the last. A bend whose legs could not fit
        # hands a span on rather than raising, so this pass declines it too,
        # instead of raising over geometry an earlier pass refused.
        a, b = points[0], points[-1]
        d = _unit(b - a)
        bent = False
        for p in points[1:-1]:
            offset = (p - a) - float(np.dot(p - a, d)) * d
            if math.hypot(float(offset[0]), float(offset[1])) > 1e-6:
                bent = True
                break
        if bent:
            leftover.append(one)
            continue

        # On the grid: the length is a cell parameter, so float noise from the
        # spine would key a distinct cell per route. Off grid keeps the exact
        # length, or the far end misses its port by up to half a dbu and
        # rounds to a crack (#29).
        length = math.hypot(float(b[0] - a[0]), float(b[1] - a[1]))
        if not off_grid:
            length = gf._snap(length)
        if length < _EPS:
            raise ValueError("place_straights got a zero-length span")

        # Align by `in_port`'s actual center and heading so a straight whose
        # ports do not sit at the local origin still lands cleanly on `a -> b`.
        cell = straight(
            **{length_param: length, cross_section_param: one.start.cross_section}
        )
        angle = math.degrees(math.atan2(float(b[1] - a[1]), float(b[0] - a[0])))
        reflection = bool(one._reflection)
        pin = cell.ports[in_port]
        pin_angle = -pin.angle if reflection else pin.angle
        theta = (angle + 180.0 - pin_angle) % 360.0
        ox, oy = _transformed_center(
            pin.center, 0.0, 0.0, theta, reflection, off_grid=True
        )
        ref = _add_ref(
            component,
            cell,
            float(a[0] - ox),
            float(a[1] - oy),
            angle=theta,
            reflection=reflection,
            off_grid=off_grid,
        )
        _claim(component, one, ref)
        link(component, one.start, ref.ports[in_port])
        link(component, ref.ports[out_port], one.end)

    return [*leftover, *errors]


# ---------------------------------------------------------------------------
# The transition (taper) pass
# ---------------------------------------------------------------------------


def _compatible(a: gf.CrossSection, b: gf.CrossSection) -> bool:
    """Whether two cross-sections make a legal straight join.

    Full equality: the transition cell must expose *exactly* the cross-section
    the route carries at each end. That strictness matters because a strip, a
    rib and a rib tip all share layer and width, so a geometry-only test would
    let a profile-changing adapter place the wrong profile. The demo's
    ``taper_cross_section`` carries the exact cross-sections and passes; a cell
    whose ports are a bare ``rect`` does not.
    """
    if a is None or b is None:
        return False
    return a == b


def place_tapers[E: ErrorSpine](
    component: gf.Component,
    spine: Spine | E | Sequence[Spine | E],
    transition: Callable[[gf.CrossSection, gf.CrossSection], gf.Component],
    *,
    prefer: Callable[[gf.CrossSection], float] | None = None,
    at: str = "start",
    off_grid: bool = False,
    in_port: str = "o1",
    out_port: str = "o2",
) -> list[Spine | E]:
    """Place a transition cell on every *straight* span whose ends disagree.

    The mirror image of :func:`place_straights`: where a plain straight claims
    uniform spans and hands transitions on, this claims transitions and hands
    the uniform spans on. Chain them (``tapers`` before ``straights``) and the
    two partition the straight geometry between them.

    ``transition`` is an *adapter*, not a fixed cell:

        transition(start_xs, end_xs) -> Component

    It is where the foundry knowledge lives -- a width taper on one layer, a
    via between two, a mode converter -- while this pass stays generic. Note it
    gets **no length**: a taper is usually *slope*-limited, so its length
    follows from the width change and is the adapter's to compute. The pass
    measures the length off the returned cell's ports instead. The cell must
    expose ``in_port`` for ``start_xs`` and ``out_port`` for ``end_xs``; one
    that does not is declined (returned as a leftover) rather than placed as a
    mismatched join.

    A transition shorter than the span it sits on leaves the rest as a uniform
    straight for the straight pass: ``strip(0.5) -> strip(1.0)`` over 40 um
    becomes a taper plus a straight on one width, not one 40 um taper. Where
    the taper sits is a *rule*, not a fixed end:

      * ``prefer`` is a key function over a cross-section. The end with the
        greater key is kept as straights, so the taper goes at the other end.
        ``prefer=lambda xs: -xs.width`` prefers narrow lines, i.e. keeps
        ``strip(0.5)`` and places the taper at the far end.
      * without ``prefer``, ``at`` decides: ``"start"``, ``"end"`` or
        ``"center"``.

    A taper longer than the span cannot fit at its slope, and (unlike a fixed
    length) cannot be compressed, so such a span is declined. A span that is
    not straight is declined the same way, not raised over. Returns the
    leftover uniform spines, which end at the placed taper's ports; the taper
    is linked to the span's ends it touches.
    """
    if at not in ("start", "end", "center"):
        raise ValueError("at must be 'start', 'end' or 'center'")
    batch, errors = _partition(spine)
    leftover: list[Spine] = []
    for one in batch:
        points = np.asarray(one.points, dtype=float)
        start_xs, end_xs = one.start.cross_section, one.end.cross_section

        # A uniform span needs no transition: that is the straight pass's job,
        # so hand it on untouched.
        if one.uniform:
            leftover.append(one)
            continue

        # Transitions need straight geometry too (they are cells with an axis).
        # A span that is not straight is declined, not raised: a later pass (or
        # the checked face) owns it.
        a, b = points[0], points[-1]
        d = _unit(b - a)
        bent = False
        for p in points[1:-1]:
            offset = (p - a) - float(np.dot(p - a, d)) * d
            if math.hypot(float(offset[0]), float(offset[1])) > 1e-6:
                bent = True
                break
        if bent:
            leftover.append(one)
            continue

        span = math.hypot(float(b[0] - a[0]), float(b[1] - a[1]))
        if span < _EPS:
            raise ValueError("place_tapers got a zero-length span")

        # Ask the adapter for a cell (it owns the taper's length and slope),
        # then check it really exposes the two ends. Declining here keeps a
        # wrong adapter from producing a route with a mismatched join; the
        # check is exact (`_compatible`), which is what distinguishes a strip
        # from a rib.
        cell = transition(start_xs, end_xs)
        if not _compatible(
            cell.ports[in_port].cross_section, start_xs
        ) or not _compatible(cell.ports[out_port].cross_section, end_xs):
            leftover.append(one)
            continue

        # The taper's own length: the straight-line distance between its two
        # ports. This is what a fixed slope made the length, read back off the
        # cell instead of guessed from the widths here.
        pin, pout = cell.ports[in_port], cell.ports[out_port]
        taper_len = math.hypot(
            float(pout.center[0] - pin.center[0]), float(pout.center[1] - pin.center[1])
        )
        if taper_len < _EPS:
            leftover.append(one)  # degenerate transition
            continue
        if taper_len > span + _EPS:
            # Fixed slope, so it cannot be squeezed into a shorter span.
            leftover.append(one)
            continue

        angle = math.degrees(math.atan2(float(b[1] - a[1]), float(b[0] - a[0])))

        # Which end to keep as straights: the rule's preference if it has one,
        # otherwise the fixed `at`.
        where = at
        if prefer is not None:
            where = "end" if prefer(start_xs) >= prefer(end_xs) else "start"

        # The taper claims one piece and the rest is a uniform straight on one
        # of the two widths, for the straight pass: before the taper, after
        # it, or both. A taper covering the whole span leaves nothing.
        if taper_len >= span - _EPS or where == "start":
            t0 = a
        elif where == "end":
            t0 = b - d * taper_len
        else:  # center
            t0 = (a + b) / 2.0 - d * (taper_len / 2.0)
        reflection = bool(one._transition_reflection)
        pin_angle = -pin.angle if reflection else pin.angle
        theta = (angle + 180.0 - pin_angle) % 360.0
        ox, oy = _transformed_center(
            pin.center, 0.0, 0.0, theta, reflection, off_grid=True
        )
        ref = _add_ref(
            component,
            cell,
            float(t0[0] - ox),
            float(t0[1] - oy),
            angle=theta,
            reflection=reflection,
            off_grid=off_grid,
        )
        _claim(component, one, ref)
        tin, tout = ref.ports[in_port], ref.ports[out_port]
        _piece(component, one, leftover, [a, tin.center], one.start, tin)
        _piece(component, one, leftover, [tout.center, b], tout, one.end)

    return [*leftover, *errors]


# ---------------------------------------------------------------------------
# The S-bend pass
#
# An S-bend is the *compound* alternative to a pair of 90-degree corners: it
# shifts the route sideways by an offset while keeping the direction.
# Geometrically a Manhattan "step" -- two consecutive corners of opposite
# handedness -- always has the two outer legs parallel again, with the middle
# leg *being* the lateral offset. Two 90-degree bends each need the bend radius
# of that middle leg, so below ``2 * radius`` the two bends would overlap and an
# S-bend is the cell that fits. This pass therefore runs *before* the bend pass:
# it claims the corner pairs (a compound pattern) and leaves the single corners
# (an atomic pattern) to the bend pass. A pass that recognises a larger pattern
# runs before one that recognises a smaller pattern inside it.
# ---------------------------------------------------------------------------


def _turns(points: np.ndarray) -> list[tuple[int, float]]:
    """The corners of a polyline as ``(index, signed turn degrees)``.

    The sign is the handedness (positive = left) and the magnitude is how far
    the route turns. Collinear vertices are skipped. The S-bend pass wants both:
    the magnitude sets the tangent room two bends would need, and the sign pairs
    *opposite* corners into a step.
    """
    turns: list[tuple[int, float]] = []
    for i in range(1, len(points) - 1):
        u = _unit(points[i] - points[i - 1])
        v = _unit(points[i + 1] - points[i])
        cross = float(u[0] * v[1] - u[1] * v[0])
        dot = float(np.dot(u, v))
        angle = math.degrees(math.atan2(cross, dot))
        if abs(angle) < 1e-6:
            continue  # straight-through vertex
        turns.append((i, angle))
    return turns


def _collinear_between(points: np.ndarray, i: int, j: int) -> bool:
    """Whether every vertex strictly between ``i`` and ``j`` lies on the line
    ``points[i] -> points[j]``. A non-90-degree corner hiding between two
    90-degree ones would make the middle leg no longer the offset, so such a
    pair is not a step."""
    b, c = points[i], points[j]
    d = c - b
    length = math.hypot(float(d[0]), float(d[1]))
    if length < _EPS:
        return False
    d = d / length
    for v in points[i + 1 : j]:
        offset = (v - b) - float(np.dot(v - b, d)) * d
        if math.hypot(float(offset[0]), float(offset[1])) > 1e-6:
            return False
    return True


def _dedupe(points: np.ndarray | list[np.ndarray | tuple[float, float]]) -> np.ndarray:
    """Drop consecutive duplicate points, so a cut that lands on a vertex
    does not leave a zero-length segment behind."""
    out = [np.asarray(points[0], dtype=float)]
    for p in points[1:]:
        p = np.asarray(p, dtype=float)
        if math.hypot(float(p[0] - out[-1][0]), float(p[1] - out[-1][1])) > _EPS:
            out.append(p)
    return np.array(out, dtype=float)


def _place_sbends_on_spine(
    component: gf.Component,
    spine: Spine,
    sbend: Callable[[float], gf.Component],
    max_offset: float | Callable[[float], float],
    in_port: str,
    out_port: str,
    off_grid: bool = False,
) -> list[Spine]:
    """Place the leftmost S-bend-fitting step of one spine, then recurse on
    the two sides.

    Recursing rather than walking segments is what makes the *centered* anchor
    natural: each S-bend cuts the spine at its two ends, and the pieces either
    side -- which may still hold their own corners -- are handed back to this
    same function. If no step fits, the whole spine is the leftover.
    """
    points = np.asarray(spine.points, dtype=float)
    for k in range(len(points) - 1):
        if (
            math.hypot(
                float(points[k + 1][0] - points[k][0]),
                float(points[k + 1][1] - points[k][1]),
            )
            < _EPS
        ):
            raise ValueError("place_sbends got a zero-length segment")
    # The profiles the route carries; an S-bend on either is a legal join, and
    # a profile change either side of it is a transition for a later pass.
    profiles = (spine.start.cross_section, spine.end.cross_section)

    turns = _turns(points)
    for k in range(len(turns) - 1):
        i, turn_i = turns[k]
        j, turn_j = turns[k + 1]
        # A *step*: two consecutive corners whose turns cancel, so the outer
        # legs come out parallel and the middle leg is a pure lateral offset.
        if abs(turn_i + turn_j) > 1e-6:
            continue
        if not _collinear_between(points, i, j):
            continue

        b, c = points[i], points[j]
        u = _unit(b - points[i - 1])  # direction travelled into the first corner
        theta = abs(turn_i)  # the turn at each corner
        if theta > 90.0 + 1e-6:
            # Only *forward* steps. An S-bend is a forward-only offset, so if
            # the middle leg points back along the incoming direction (the
            # spine doubles back) the S-bend would straighten it rather than
            # follow it. Leave such a step to the bend pass.
            continue
        m = math.hypot(float(c[0] - b[0]), float(c[1] - b[1]))  # middle leg
        if m < _EPS:
            continue

        # The rule says when two bends are too tight: a bend of angle `theta`
        # needs `R * tan(theta / 2)` of the shared middle leg, so two fit iff
        # `m >= 2 R tan(theta / 2)`. `max_offset` is that bound -- a number (the
        # Manhattan case, where `m` is the offset and the bound is `2R`), or a
        # function of the turn angle for arbitrary corners.
        bound = (
            max_offset if isinstance(max_offset, (int, float)) else max_offset(theta)
        )
        if m >= bound - _EPS:
            continue  # two bends fit here

        # The lateral offset the S-bend must make: the middle leg's component
        # perpendicular to the incoming direction.
        n = np.array([-u[1], u[0]])  # left of the incoming direction
        offset = float(np.dot(c - b, n))  # signed
        if abs(offset) < _EPS:
            continue

        # Reflecting the cell also flips its lateral displacement. Compensate
        # in the adapter so the output still lands on the planned leg.
        reflected = bool(spine._reflection)
        cell = sbend(gf._snap(-offset if reflected else offset))
        pin, pout = cell.ports[in_port], cell.ports[out_port]
        if not (
            any(_compatible(pin.cross_section, xs) for xs in profiles)
            and any(_compatible(pout.cross_section, xs) for xs in profiles)
        ):
            continue

        # Measure the cell back: length along its axis, offset to the side.
        d = np.asarray(pout.center, dtype=float) - np.asarray(pin.center, dtype=float)
        length = float(d[0])
        cell_offset = abs(float(d[1]))
        if length <= _EPS or abs(cell_offset - abs(offset)) > 1e-3:
            continue  # adapter did not make this offset

        # Center the S-bend's length on the midpoint of the two corners (for 90
        # degrees that is the shared corner coordinate, as before). `p` is the
        # start's distance along the incoming leg from the previous vertex.
        a = math.hypot(float(b[0] - points[i - 1][0]), float(b[1] - points[i - 1][1]))
        cos_theta = math.cos(math.radians(theta))
        c_u = a + m * cos_theta  # the second corner's position along u
        p = (a + c_u) / 2.0 - length / 2.0
        # P must lie on the incoming segment AB, and Q on the outgoing CD.
        if p < -_EPS or p > a + _EPS:
            continue
        d_len = math.hypot(
            float(points[j + 1][0] - c[0]), float(points[j + 1][1] - c[1])
        )
        q = p + length
        if q < c_u - _EPS or q > c_u + d_len + _EPS:
            continue

        start = points[i - 1] + p * u
        angle = math.degrees(math.atan2(float(u[1]), float(u[0])))
        ref = _add_ref(
            component,
            cell,
            float(start[0]),
            float(start[1]),
            angle=angle,
            reflection=reflected,
            off_grid=off_grid,
        )

        # Split at the placed cell's two ports and recurse on each side: the
        # pieces end at those ports.
        _claim(component, spine, ref)
        placed_in, placed_out = ref.ports[in_port], ref.ports[out_port]
        sides: list[Spine] = []
        _piece(
            component,
            spine,
            sides,
            [*points[:i], placed_in.center],
            spine.start,
            placed_in,
        )
        _piece(
            component,
            spine,
            sides,
            [placed_out.center, *points[j + 1 :]],
            placed_out,
            spine.end,
        )
        leftover: list[Spine] = []
        for side in sides:
            leftover += _place_sbends_on_spine(
                component, side, sbend, max_offset, in_port, out_port, off_grid
            )
        return leftover

    return [spine]  # no fit: hand the whole spine on


def place_sbends[E: ErrorSpine](
    component: gf.Component,
    spine: Spine | E | Sequence[Spine | E],
    sbend: Callable[[float], gf.Component],
    *,
    max_offset: float | Callable[[float], float],
    off_grid: bool = False,
    in_port: str = "o1",
    out_port: str = "o2",
) -> list[Spine | E]:
    """Replace S-bend-fitting steps with ``sbend``, before the bend pass.

    ``sbend`` is an adapter parametric on the **signed** offset:

        sbend(offset) -> Component

    It owns the cell's length and handedness (that is the shape rule); the pass
    measures the length back off the returned ports. The cell must offset by
    ``offset`` (negative to the right), with ``o1`` at the origin facing 180 and
    ``o2`` at ``(length, offset)`` facing 0 -- i.e.
    ``demo.bends.bend_s(size=(length, offset))``. For a mirrored asymmetric
    start the adapter receives the opposite offset before reflection.
    Its ports must carry exactly the route's cross-sections.

    A ``step`` is two consecutive corners whose turns cancel (``+theta`` then
    ``-theta``) **and** that do not double back (``theta <= 90``: the middle leg
    has no component *against* the incoming direction), so the outer legs are
    parallel and the middle leg is a forward lateral offset. It is claimed when
    the middle leg is shorter than ``max_offset``,
    which is the point below which two bends of that angle would overlap: a
    bend needs ``R * tan(theta / 2)`` of the shared leg, so two need
    ``2 R tan(theta / 2)``. Pass that as a **number** (the Manhattan case, whose
    robot corners are 90 degrees so it is ``2 * radius``), or as a **function
    of the turn angle** for arbitrary corners.

    The S-bend is centered on the step. If it fits neither the incoming nor
    the outgoing leg it is **not** placed (and not capped): the spine is
    returned as a leftover for a later pass. It runs before the bend pass,
    because a bend would otherwise consume one corner of the pair.
    """
    batch, errors = _partition(spine)
    leftover: list[Spine] = []
    for one in batch:
        leftover.extend(
            _place_sbends_on_spine(
                component, one, sbend, max_offset, in_port, out_port, off_grid
            )
        )
    return [*leftover, *errors]


# ---------------------------------------------------------------------------
# The crossing pass
#
# The only pass that reads *across* spines: two same-layer routes that cross
# must cross through a cell, not just overlap. It runs first, on the full
# work-list, because a crossing arm is large and must claim the intersection
# before any per-spine pass splits or consumes those segments. A crossing that
# cannot be placed is a *requirement* the geometry imposes, not a pattern a pass
# may decline, so this pass raises instead of leaving a silent overlap.
# ---------------------------------------------------------------------------


def _segments(points: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """A polyline's vertices and their cumulative arc lengths."""
    pts = np.asarray(points, dtype=float)
    cum = [0.0]
    for k in range(len(pts) - 1):
        cum.append(
            cum[-1]
            + math.hypot(
                float(pts[k + 1][0] - pts[k][0]), float(pts[k + 1][1] - pts[k][1])
            )
        )
    return pts, cum


def _point_at(points: np.ndarray, cum: Sequence[float], s: float) -> np.ndarray:
    """The point at arc length ``s`` along the polyline."""
    s = max(0.0, min(s, cum[-1]))
    for k in range(len(points) - 1):
        if s <= cum[k + 1] + 1e-12:
            span = cum[k + 1] - cum[k]
            t = 0.0 if span < 1e-12 else (s - cum[k]) / span
            return points[k] + t * (points[k + 1] - points[k])
    return points[-1]


def _subspine(
    points: np.ndarray, cum: Sequence[float], s0: float, s1: float
) -> np.ndarray:
    """The sub-polyline between arc lengths ``s0`` and ``s1``, keeping its
    vertices -- so a remnant still carries the corners a later pass must see."""
    out = [np.asarray(_point_at(points, cum, s0), dtype=float)]
    for k in range(1, len(points) - 1):
        if s0 + 1e-9 < cum[k] < s1 - 1e-9:
            out.append(np.asarray(points[k], dtype=float))
    out.append(np.asarray(_point_at(points, cum, s1), dtype=float))
    return np.array(out, dtype=float)


def _segment_intersection(
    p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray
) -> tuple[float, float, np.ndarray] | None:
    """The *interior transversal* intersection of segments ``p1p2`` and
    ``q1q2`` as ``(t, u, point)`` with both parameters in ``(0, 1)``, or
    ``None``. Parallel, collinear and endpoint-touching are not crossings."""
    r = p2 - p1
    s = q2 - q1
    denom = float(r[0] * s[1] - r[1] * s[0])
    if abs(denom) < 1e-12:
        return None
    qp = q1 - p1
    t = float(qp[0] * s[1] - qp[1] * s[0]) / denom
    u = float(qp[0] * r[1] - qp[1] * r[0]) / denom
    if not (1e-9 < t < 1.0 - 1e-9 and 1e-9 < u < 1.0 - 1e-9):
        return None
    return t, u, p1 + t * r


def place_crossings[E: ErrorSpine](
    component: gf.Component,
    spine: Spine | E | Sequence[Spine | E],
    crossing: Callable[[float], gf.Component],
    *,
    off_grid: bool = False,
    a_ports: tuple[str, str] = ("o1", "o3"),
    b_ports: tuple[str, str] = ("o4", "o2"),
) -> list[Spine | E]:
    """Place a crossing wherever two spines cross, then split both there.

    The one multi-spine pass. It takes the whole work-list, finds every
    transversal intersection between *different* spines, and for each seats a
    crossing cell centred on the intersection with its two axes along the two
    spines. Both spines are then cut at the crossing's four ports and the
    complements returned, so the crossing owns the overlap and the rest stays
    straight for the later passes. Run it **first**: a crossing arm is much
    larger than a bend's tangent, and later passes would otherwise split or
    consume the segment first.

    ``crossing(angle) -> Component`` is the adapter, parametric on the crossing
    angle. The cell must be centred, mirror-symmetric about its two axes, and
    expose two perpendicular through-axes as ``a_ports`` (in, out) and
    ``b_ports`` (in, out); the arm lengths are read off it. Centred and
    symmetric together are what let the pass place every crossing without a
    reflection. ``demo.waveguides.crossing()`` is the 90-degree one.

    A crossing is a **requirement**: if the two spines do not cross at a right
    angle, or an arm does not fit its leg, this raises -- it never leaves the
    two routes to be materialized independently (which would place crossing
    waveguides with no crossing between them).
    """
    batch, errors = _partition(spine)
    info = [_segments(one.points) for one in batch]
    consumed = [[] for _ in batch]  # per spine: (s0, s1, port_in, port_out)

    for a in range(len(batch)):
        for b in range(a + 1, len(batch)):
            pa, ca = info[a]
            pb, cb = info[b]
            for ka in range(len(pa) - 1):
                for kb in range(len(pb) - 1):
                    hit = _segment_intersection(pa[ka], pa[ka + 1], pb[kb], pb[kb + 1])
                    if hit is None:
                        continue
                    t, u, x = hit
                    u_a = _unit(pa[ka + 1] - pa[ka])
                    u_b = _unit(pb[kb + 1] - pb[kb])
                    cos = abs(float(np.dot(u_a, u_b)))
                    if cos > 1e-6:
                        angle = math.degrees(math.acos(min(1.0, cos)))
                        raise ValueError(
                            f"spines cross at {tuple(round(v, 6) for v in x)} "
                            f"at {angle:.1f} degrees; no crossing cell for "
                            "that angle"
                        )

                    cell = crossing(90.0)
                    pa_in, pa_out = a_ports
                    pb_in, pb_out = b_ports
                    p_in_a = np.asarray(cell.ports[pa_in].center, dtype=float)
                    p_out_a = np.asarray(cell.ports[pa_out].center, dtype=float)
                    p_in_b = np.asarray(cell.ports[pb_in].center, dtype=float)
                    p_out_b = np.asarray(cell.ports[pb_out].center, dtype=float)
                    for xs_a, xs_b in (
                        (cell.ports[pa_in].cross_section, batch[a].start.cross_section),
                        (cell.ports[pa_out].cross_section, batch[a].end.cross_section),
                        (cell.ports[pb_in].cross_section, batch[b].start.cross_section),
                        (cell.ports[pb_out].cross_section, batch[b].end.cross_section),
                    ):
                        if not _compatible(xs_a, xs_b):
                            raise ValueError(
                                "the crossing cell's ports do not match the "
                                "route's cross-sections"
                            )

                    da = (
                        math.hypot(
                            float(p_out_a[0] - p_in_a[0]), float(p_out_a[1] - p_in_a[1])
                        )
                        / 2.0
                    )
                    db = (
                        math.hypot(
                            float(p_out_b[0] - p_in_b[0]), float(p_out_b[1] - p_in_b[1])
                        )
                        / 2.0
                    )
                    centre = (p_in_a + p_out_a) / 2.0

                    # Center the cell on the crossing, x-axis along the first
                    # spine. The cell is centred and mirror-symmetric, so a
                    # right-turning second spine needs no reflection.
                    theta = math.atan2(float(u_a[1]), float(u_a[0]))
                    cx, cy = float(centre[0]), float(centre[1])
                    cx, cy = (
                        cx * math.cos(theta) - cy * math.sin(theta),
                        cx * math.sin(theta) + cy * math.cos(theta),
                    )
                    ref = _add_ref(
                        component,
                        cell,
                        float(x[0]) - cx,
                        float(x[1]) - cy,
                        angle=math.degrees(theta),
                        off_grid=off_grid,
                    )

                    # The arms must lie on the two leg segments, not overrun.
                    s_a = ca[ka] + t * (ca[ka + 1] - ca[ka])
                    s_b = cb[kb] + u * (cb[kb + 1] - cb[kb])
                    if (
                        s_a - da < ca[ka] - 1e-9
                        or s_a + da > ca[ka + 1] + 1e-9
                        or s_b - db < cb[kb] - 1e-9
                        or s_b + db > cb[kb + 1] + 1e-9
                    ):
                        raise ValueError(
                            f"crossing arm does not fit the leg at "
                            f"{tuple(round(v, 6) for v in x)}"
                        )
                    # Each spine enters the crossing at the placed port nearest
                    # its arm's near end and leaves at the one nearest its far
                    # end.
                    for index, s_mid, half, names, (pts, cum) in (
                        (a, s_a, da, a_ports, (pa, ca)),
                        (b, s_b, db, b_ports, (pb, cb)),
                    ):
                        near = _point_at(pts, cum, s_mid - half)
                        ports = sorted(
                            (ref.ports[name] for name in names),
                            key=lambda port: float(
                                np.hypot(*(np.asarray(port.center, float) - near))
                            ),
                        )
                        _claim(component, batch[index], ref, through=2 * half)
                        consumed[index].append(
                            (s_mid - half, s_mid + half, ports[0], ports[1])
                        )

    leftover: list[Spine] = []
    for idx, one in enumerate(batch):
        points, cum = info[idx]
        produced = one.start
        prev = 0.0
        for s0, s1, port_in, port_out in sorted(
            consumed[idx], key=lambda item: item[0]
        ):
            if s0 < prev - 1e-9:
                raise ValueError("two crossings are too close on one spine")
            piece = _subspine(points, cum, prev, s0)
            _piece(
                component,
                one,
                leftover,
                [produced.center, *piece[1:-1], port_in.center],
                produced,
                port_in,
            )
            produced = port_out
            prev = s1
        piece = _subspine(points, cum, prev, cum[-1])
        _piece(
            component,
            one,
            leftover,
            [produced.center, *piece[1:-1], one.end.center],
            produced,
            one.end,
        )
    return [*leftover, *errors]


# ---------------------------------------------------------------------------
# The electrical (polygon) passes
#
# The same work-list contract, but a pass *bakes polygons* instead of placing
# cells: a uniform run is an `extrude` sweep and a width change a bounded taper
# polygon. Nothing is referenced, so the component ends up with its own
# geometry -- the region a fab tool sees.
#
# ---------------------------------------------------------------------------


def _sweep(
    component: gf.Component, spine: Spine, ports: tuple[str, str] | None = None
) -> None:
    """Reverse only the sweep samples, never the caller's spine or links."""
    points = spine.points
    if spine._reflection:
        points = points[::-1]
        if ports is not None:
            ports = (ports[1], ports[0])
    gf.extrude(component, spine.start.cross_section, points, ports=ports)
    if (trace := _link_state(component).traces.get(spine)) is not None:
        trace.swept += spine.length
    link(component, spine.start, spine.end)


def place_extrude[E: ErrorSpine](
    component: gf.Component,
    spine: Spine | E | Sequence[Spine | E],
    *,
    ports: tuple[str, str] | None = None,
) -> list[Spine | E]:
    """Sweep a uniform profile along each span as **polygons**, not cells.

    The electrical counterpart of :func:`place_straights`: a span whose two
    ends carry the same cross-section is swept with ``gdsfactory.extrude`` (one
    polygon per band), so the component gains geometry rather than a reference;
    a span whose ends differ is a transition, handed on to
    :func:`place_taper_polygon`. Corners and any angle come for free -- the
    sweep handles the join and the vertices are integers. A sweep places no
    cell, so it links the span's two ends to each other.
    """
    batch, errors = _partition(spine)
    leftover: list[Spine] = []
    for one in batch:
        if not one.uniform:
            leftover.append(one)
            continue
        _sweep(component, one, ports)
    return [*leftover, *errors]


def _cut(
    points: np.ndarray, cross_section: gf.CrossSection, *, mirror: bool = False
) -> gf.Port:
    """A free `gf.Port` at the end of `points`, where a pass cuts a spine
    without placing a cell; the two pieces either side share it."""
    points = np.asarray(points, dtype=float)
    return gf.Port(
        center=(float(points[-1][0]), float(points[-1][1])),
        orientation=_heading(points[-2] - points[-1]) % 360.0,
        cross_section=cross_section,
        mirror=mirror,
    )


def _taper_offsets(
    start_xs: gf.CrossSection,
    end_xs: gf.CrossSection,
    points: np.ndarray,
) -> dict[int, tuple[Sequence[float], Sequence[float]]] | None:
    """Per-point band edges interpolating ``start_xs`` into ``end_xs`` along
    ``points``, for ``extrude(band_offsets=…)``; ``None`` when the two profiles
    do not share a band structure (a layer change is a via, not a taper)."""
    first, last = start_xs.bands(), end_xs.bands()
    if len(first) != len(last):
        return None
    pts = np.asarray(points, dtype=float)
    cum = np.concatenate(
        [[0.0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))]
    )
    total = cum[-1] if cum[-1] > _EPS else 1.0
    offsets: dict[int, tuple[Sequence[float], Sequence[float]]] = {}
    for band, ((layer1, low1, high1), (layer2, low2, high2)) in enumerate(
        zip(first, last)
    ):
        if layer1 != layer2:
            return None
        offsets[band] = (
            [float((1 - s) * high1 + s * high2) for s in cum / total],
            [float((1 - s) * low1 + s * low2) for s in cum / total],
        )
    return offsets


def place_taper_polygon[E: ErrorSpine](
    component: gf.Component,
    spine: Spine | E | Sequence[Spine | E],
    taper: Callable[[gf.CrossSection, gf.CrossSection], float],
    *,
    prefer: Callable[[gf.CrossSection], float] | None = None,
    at: str = "start",
    ports: tuple[str, str] | None = None,
) -> list[Spine | E]:
    """Place a bounded, fixed-slope width taper as a polygon, leaving uniform
    runs for :func:`place_extrude`.

    ``taper(start_xs, end_xs) -> float`` is the adapter -- it owns the slope
    rule and returns the taper's *length*. The taper is swept over that length
    at the chosen end (``prefer`` overrides ``at``), interpolating the band
    edges from the start profile to the end profile with ``extrude``'s
    ``band_offsets``; the rest of the spine is a uniform run. A taper at least
    as long as the spine sweeps the whole of it.

    This is the real taper the built-in polygon router necks away instead: a bounded transition, not a whole-route interpolation.

    The taper and the uniform run meet at a cut with no cell behind it: one
    free ``gf.Port`` that ends the one piece and starts the other, so the
    links either side join up.
    """
    batch, errors = _partition(spine)
    leftover: list[Spine] = []
    for one in batch:
        points = np.asarray(one.points, dtype=float)
        if one.uniform:
            leftover.append(one)
            continue
        start_xs, end_xs = one.start.cross_section, one.end.cross_section
        _, cum = _segments(points)
        total = cum[-1]
        length = float(taper(start_xs, end_xs))
        where = at
        if prefer is not None:
            where = "end" if prefer(start_xs) >= prefer(end_xs) else "start"
        if length >= total - 5e-4:
            taper_pts = points
        elif where == "start":
            taper_pts = _subspine(points, cum, 0.0, length)
        else:
            taper_pts = _subspine(points, cum, total - length, total)
        reflected = bool(one._transition_reflection)
        if reflected:
            sweep_pts = taper_pts[::-1]
            offsets = _taper_offsets(end_xs, start_xs, sweep_pts)
            sweep_xs = end_xs
            sweep_ports = (ports[1], ports[0]) if ports is not None else None
        else:
            sweep_pts = taper_pts
            offsets = _taper_offsets(start_xs, end_xs, sweep_pts)
            sweep_xs = start_xs
            sweep_ports = ports
        if offsets is None:
            leftover.append(one)  # not a taper: a layer or band change
            continue
        gf.extrude(
            component, sweep_xs, sweep_pts, band_offsets=offsets, ports=sweep_ports
        )
        if (trace := _link_state(component).traces.get(one)) is not None:
            trace.swept += float(np.sum(np.hypot(*np.diff(taper_pts, axis=0).T)))
        if length >= total - 5e-4:
            link(component, one.start, one.end)
        elif where == "start":
            cut = _cut(taper_pts, end_xs, mirror=reflected)
            link(component, one.start, cut)
            _piece(
                component,
                one,
                leftover,
                _subspine(points, cum, length, total),
                cut,
                one.end,
            )
        else:
            rest = _subspine(points, cum, 0.0, total - length)
            cut = _cut(rest, start_xs, mirror=not reflected)
            _piece(component, one, leftover, rest, one.start, cut)
            link(component, cut, one.end)
    return [*leftover, *errors]


# ---------------------------------------------------------------------------
# Composition and the placer
#
# A *materializer* is anything with the shape
#
#     materialize(component, spines) -> leftover
#
# where `spines` is a single Spine or an iterable, and the result is an iterable
# of Spine. It places what it can into `component` and returns what it did not
# claim. It never raises for not-placing -- that is exactly what makes a
# materializer a *tool of composition*: its leftovers are another materializer's
# input. Only structural errors (not a polyline, zero-length span) still raise,
# because those cannot be handed on as work.
#
# The placement tools above take extra arguments (which bend, which straight).
# Bind those with `functools.partial` to get the two-argument shape, e.g.
#
#     bends = partial(place_bends_at_corners, bend=demo.bends.bend_euler(radius=5.0))
# ---------------------------------------------------------------------------


def _describe(spine: Spine | ErrorSpine) -> str:
    """A one-line description of a leftover, for a placer's error message."""
    if isinstance(spine, ErrorSpine):
        return spine.message
    a, b = spine.points[0], spine.points[-1]
    start = tuple(round(float(v), 3) for v in a)
    end = tuple(round(float(v), 3) for v in b)
    kind = "uniform" if spine.uniform else "transition"
    return f"{start} -> {end} ({len(spine.points)} points, {kind} cross-section)"


class UnplacedError(ValueError):
    """A placer ran a materializer that left spines unplaced."""


def chain(
    *materializers: Callable[[gf.Component, list[Spine]], list[Spine] | None],
) -> _Pass:
    """One materializer that runs ``materializers`` in order, threading
    leftovers.

    Each pass claims what it can from what the previous one left; the residual
    work-list is what the last pass returns. This is how "bends then straights
    then taper" becomes a *single* materializer, which can itself be composed
    with more passes or handed to :func:`place`/:func:`place_all`.
    """

    def materialize[E: ErrorSpine](
        component: gf.Component, spines: Spine | E | Sequence[Spine | E]
    ) -> list[Spine | E]:
        # Start from the work-list and let every pass reduce it. A pass that
        # empties it stops the chain: there is nothing left for later passes.
        leftover, errors = _partition(spines)
        if errors and not leftover:
            return [*errors]
        for materializer in materializers:
            # A body that places everything may `return None`, as `place`
            # allows; that is no leftovers.
            leftover = list(materializer(component, leftover) or ())
            if not leftover:
                break
        return [*leftover, *errors]

    return materialize


def place[E: ErrorSpine](
    component: gf.Component,
    materializer: Callable[[gf.Component, list[Spine]], list[Spine] | None],
    spines: Spine | E | Sequence[Spine | E],
) -> list[Spine | E]:
    """Run ``materializer`` on ``spines`` into ``component``, non-strictly.

    Returns the leftovers. This is the composable primitive: because it never
    raises for unplaced work, its result can be fed to another materializer.
    It is the **partial** face, and it agrees with the pass names
    (``place_straights``): place what you can, return the rest.

    """
    batch, errors = _partition(spines)
    if errors and not batch:
        return [*errors]
    return [*(materializer(component, batch) or ()), *errors]


def measure_bend(bend: gf.Component) -> tuple[float, float]:
    """Measure a 90-degree bend's ``(entry, exit)`` footprint in µm from its ports.

    Extends the two perpendicular port tangents to their intersection and
    returns the distances from the incoming port and to the outgoing port.
    Pass the result directly to ``gf.plan.manhattan(pairs, bend=...)``.
    """
    from gdsfactory._routes import _measure_bend

    return _measure_bend(bend).arms


def _run_atomic(
    component: gf.Component,
    run: Callable[[gf.Component, list[Spine]], list[Spine] | None],
    batch: list[Spine],
) -> tuple[list[Spine], list[Route]]:
    """Stage geometry, connectivity and route attribution before copying."""
    from gdsfactory._routes import _build_routes, _record_routes

    scratch = gf.Component(f"{component.name}__route_{_scratch_serial()}")
    state = _link_state(scratch)
    state.capture = True
    # Repeated inputs are distinct jobs even when the caller passed the
    # same object twice. A shallow copy shares the immutable points and ports.
    work = []
    for spine in batch:
        slot = copy(spine) if spine in state.traces else spine
        state.traces[slot] = _Trace()
        work.append(slot)
    traces = [state.traces[slot] for slot in work]
    leftover = list(run(scratch, work) or ())
    if leftover:
        return leftover, []

    placed = list(scratch.insts)
    if not state.recorded:
        _record_routes(scratch, placed, batch)
    routes = _build_routes(batch, placed, traces)

    # Resolve every scratch port while failure can still discard the whole
    # batch. In particular a legal reference can have an unrepresentable
    # magnified aperture, or a pass can remove an instance it linked.
    originals = {inst.instance: inst for inst in placed}
    origins = {}
    for pair in state.recorded:
        for port in pair:
            if not isinstance(port, gf.Port):
                raise TypeError("a route link requires two gf.Port endpoints")
            origin = scratch._port_origin(port)
            if origin is not None:
                idx, name = origin
                if idx not in originals:
                    raise UnplacedError("route links a removed instance")
                originals[idx].ports[name]
                origins[port] = origin

    copies = dict(component._copy_from(scratch))

    def remap(port: gf.Port) -> gf.Port:
        if port not in origins:
            return port
        idx, name = origins[port]
        return copies[idx].ports[name]

    for first, second in state.recorded:
        link(component, remap(first), remap(second))
    for route in routes:
        route.instances = tuple(copies[inst.instance] for inst in route.instances)
    return [], routes


def run_atomic(
    component: gf.Component,
    run: Callable[[gf.Component], list[Spine] | None],
    spines: Spine | Sequence[Spine],
) -> list[Spine]:
    """Run ``run`` over a scratch component; copy its work only if it places it all.

    ``run`` takes a component, places `spines` in it and returns what it could
    not place. The caller's component is left untouched both when the work-list
    is not empty and when ``run`` raises, so a route is either whole or absent.
    A complete run is copied over, and its routes are recorded from the copies.
    Returns the leftovers.
    """
    batch = [spines] if isinstance(spines, Spine) else list(spines)
    if not batch:
        return []
    leftover, _ = _run_atomic(component, lambda c, _: run(c), batch)
    return leftover


_SCRATCH = [0]


def _scratch_serial() -> int:
    """A number that keeps scratch component names apart in one session."""
    _SCRATCH[0] += 1
    return _SCRATCH[0]


def place_all(
    component: gf.Component,
    materializer: Callable[[gf.Component, list[Spine]], list[Spine] | None],
    spines: Spine | ErrorSpine | Sequence[Spine | ErrorSpine],
) -> list[Route]:
    """Run ``materializer`` and require that it places *everything*.

    This is the terminal, **checked** face of the composition. It is
    deliberately **not** a materializer: it is the thing that decides a route is
    allowed to have leftovers, whereas a materializer must return them so it can
    compose.

    It runs over a scratch component, so a component that cannot place
    everything keeps none of it: not the part that was placed before the
    failure. Coincident-port spines (shorter than 0.0005 µm) are linked
    directly once the rest of the batch succeeds. Raises :class:`UnplacedError`,
    listing every span that was not placed, so a route is never silently
    incomplete. Returns one :class:`Route` per input spine in input order.
    """
    batch = _checked_batch(spines)
    joins = {
        i: Route(one, layer=one.start.layer, width=one.start.width)
        for i, one in enumerate(batch)
        if one.length < 5e-4
    }
    active = [one for i, one in enumerate(batch) if i not in joins]
    placed: list[Route] = []
    if active:
        leftover, placed = _run_atomic(component, materializer, active)
        require_placed(leftover)
    for join in joins.values():
        link(component, join.start, join.end)
    results = iter(placed)
    return [joins[i] if i in joins else next(results) for i in range(len(batch))]


def require_placed(leftover: Sequence[Spine | ErrorSpine] | None) -> None:
    """Raise :class:`UnplacedError` for a non-empty work-list, else return.

    The checked face for a caller that already **ran** a materializer itself:
    the route driver runs the declared implementation and then requires the
    route to be complete.

    """
    leftover = list(leftover or ())
    if leftover:
        lines = "\n".join(f"  - {_describe(one)}" for one in leftover)
        raise UnplacedError(f"{len(leftover)} spine(s) could not be placed:\n{lines}")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def plot_spines(
    spines: Spine | _HasSpine | Sequence[Spine | _HasSpine] | np.ndarray,
    materialized: gf.Component | None = None,
) -> bytes:
    """Render one or more spines, and optionally the component on them.

    A *tool*, not a notebook helper: the Manhattan and non-Manhattan notebooks
    both call it, so a route looks the same in each. It draws the realized
    geometry in gdsfactory10's renderer, every spine as a thin path, and each spine's
    two ends marked and coloured by their own cross-section. ``spines`` is a
    :class:`Spine` or an iterable; returns what ``Component.plot()`` returns.
    A placed route draws as the spine it covers.
    """
    if isinstance(spines, Spine) or isinstance(getattr(spines, "spine", None), Spine):
        items: Sequence[Spine | _HasSpine] = [cast("Spine | _HasSpine", spines)]
    else:
        items = cast("Sequence[Spine | _HasSpine]", spines)
    view = gf.Component("plot_spines")
    if materialized is not None:
        # Bake the realized route in: it is usually an unstored scratch
        # component, and plot() writes a GDS that cannot resolve a reference to
        # something the library does not hold. flatten(merge=False) bakes its
        # geometry (and its children's) without welding anything.
        view << materialized
        view.flatten(merge=False)
    width = 0.05
    for item in items:
        one = item if isinstance(item, Spine) else item.spine
        view.add_path((0, 0), width, np.asarray(one.points, dtype=float))
        for point, cross_section in (
            (one.points[0], one.start.cross_section),
            (one.points[-1], one.end.cross_section),
        ):
            layer = int(md5(cross_section.name.encode()).hexdigest(), 16) % 10 + 1
            x, y = float(point[0]), float(point[1])
            view.add_polygon(
                [
                    (x - width, y - width),
                    (x - width, y + width),
                    (x + width, y + width),
                    (x + width, y - width),
                ],
                (layer, 0),
            )
    return view.plot()


def bends_and_straights(
    component: gf.Component,
    spines: list[Spine],
    *,
    straight: str | None = None,
    bend: str | None = None,
    bend_right: str | None = None,
    radius: float | None = None,
    transition: str | None = None,
) -> None:
    """The SDK's fallback bend-and-straight materializer.

    Without an explicit radius, each spine uses 10 µm or its profile's
    minimum, whichever is larger. An explicit radius is never enlarged.

    `straight`/`bend`/`bend_right` are **encoded references** (a JSON string of
    the `{kind, definition, params}` form), resolved to partially-applied
    factories and planned by `_plan_bends`, so the route matches the
    legacy materializer's decomposition (a straight per run, a quarter-turn
    bend per corner, using `bend_right` — or `angle=-90` on an asymmetric
    profile — and mirroring a single bend only on symmetric profiles).
    Registered with the extension (`_gdsf.register_factory`) as
    `gdsf.builtin.bends_and_straights`, so `route_single` names it without a
    project store or a declared project materializer.

    """
    plans = _plan_runs(
        spines,
        straight=straight,
        bend=bend,
        bend_right=bend_right,
        radius=radius,
        transition=transition,
    )
    for spine, pieces in zip(spines, plans, strict=True):
        _place_run(component, spine, pieces)


def _plan_runs(
    spines: list[Spine],
    *,
    straight: str | gt.ComponentFactory | None = None,
    bend: str | gt.ComponentFactory | None = None,
    bend_right: str | gt.ComponentFactory | None = None,
    radius: float | None = None,
    transition: str | gt.ComponentFactory | None = None,
    route_profile: gf.CrossSection | None = None,
    fixed_bend: gf.Component | None = None,
    fixed_bend_right: gf.Component | None = None,
    hands: _BendHands | None = None,
) -> list[_Placements]:
    """Plan every spine's straights and corners.

    `straight` / `bend` / `bend_right` / `transition` are encoded references
    or live factories, built at each spine's radius. `fixed_bend` /
    `fixed_bend_right` are live built cells that win over the encoding: the
    router hands a built bend over as the cell itself so the materializer
    places exactly the cell the planner measured, instead of rebuilding its
    reference at the route's radius.
    """
    import json
    from functools import partial

    def factory(
        spec: str | gt.ComponentFactory | None,
    ) -> gt.ComponentFactory | None:
        if isinstance(spec, str):
            return _resolve_pcell(json.loads(spec)) if spec else None
        return spec

    straight_factory = factory(straight)
    bend_factory = fixed_bend if fixed_bend is not None else factory(bend)
    bend_right_factory = (
        fixed_bend_right if fixed_bend_right is not None else factory(bend_right)
    )
    transition_factory = factory(transition)

    def plan(spine: Spine) -> _Placements:
        # An explicit route profile can differ from the port it connects.
        # A direct materializer call instead plans each spine on its own.
        profile = route_profile if route_profile is not None else spine._radius_profile
        start_mirror = spine.start.mirror
        if spine.uniform and profile == spine.start.cross_section:
            start_mirror = bool(spine._reflection)
        return _plan_bends(
            spine.points,
            straight_factory or partial(gf.c.straight, cross_section=profile),
            bend_factory or partial(gf.c.bend_euler, cross_section=profile),
            _default_radius(profile, radius),
            radius_profile=profile,
            transition=transition_factory,
            from_=spine.start.cross_section,
            to=spine.end.cross_section,
            bend_right=bend_right_factory,
            hands=hands,
            start_mirror=start_mirror,
        )

    return [plan(spine) for spine in spines]


def _place_run(
    component: gf.Component, spine: Spine, pieces: _Placements
) -> list[_gdsf.Instance]:
    from gdsfactory._routes import _record_route, _route_ports

    # The cells go down in spine order, each entered at its first route
    # port: link the chain from the spine's start to its end. A cell without two route ports falls back to geometric
    # matching for this spine so a multi-spine batch cannot drop it.
    placed = [component.add_ref(cell, *transform) for cell, transform in pieces]
    for instance in placed:
        _claim(component, spine, instance)
    domain = getattr(spine.start, "domain", None) or getattr(spine.end, "domain", None)
    chain = [_route_ports(inst, domain) for inst in placed]
    if any(len(ports) < 2 for ports in chain):
        _record_route(component, spine.start, spine.end, placed, points=spine.points)
        return placed
    ends = [
        spine.start,
        *(port for ports in chain for port in ports[:2]),
        spine.end,
    ]
    for first, second in zip(ends[::2], ends[1::2]):
        link(component, first, second)
    return placed


# The SDK's fallback bend-and-straight materializer, registered
# with the extension when this module is imported, rather than by
# `@materializer`, which declares against an open store: `route_single`/`route`
# must name it at import, with no project store and no project-declared
# materializer.
#
_gdsf.register_factory(
    "materializer", "gdsf.builtin.bends_and_straights", bends_and_straights
)
