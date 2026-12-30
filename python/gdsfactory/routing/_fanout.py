"""Shared lane-planning helpers for routing containers (`add_edge_couplers`, `add_fiber_array_group`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gdsfactory import _gdsf, _planning
from gdsfactory._routes import _default_radius

if TYPE_CHECKING:
    import gdsfactory as gf
    from gdsfactory._materializer import ConfiguredMaterializer, _Materializer
    from gdsfactory._materializers import Spine
    from gdsfactory._routes import _BendHands
    from gdsfactory.typings import Port

    type MaterializerArg = (
        _Materializer
        | ConfiguredMaterializer
        | Callable[..., list[Spine] | None]
        | Mapping[str, object]
    )


def _tolerance() -> float:
    """Half a database unit, in um: positions closer than this are the same."""
    return _gdsf.dbu() / 2


def _snap(value: float) -> float:
    """Snap `value` to the active project grid."""
    return _gdsf.snap(float(value))


def _ceil_grid(value: float) -> float:
    """Smallest active-grid multiple at or above `value`."""
    dbu = _gdsf.dbu()
    return _snap(math.ceil(value / dbu - 1e-3) * dbu)


def _floor_grid(value: float) -> float:
    """Largest active-grid multiple at or below `value`."""
    dbu = _gdsf.dbu()
    return _snap(math.floor(value / dbu + 1e-3) * dbu)


@dataclass(frozen=True)
class _Rules:
    """The distances the lanes keep, in um."""

    leg: float
    """The length of each leg a bend consumes at a corner."""
    width: float
    """Width of a lane."""
    separation: float
    """Gap between neighbouring lanes, and between a lane and a bounding box."""

    @property
    def lane(self) -> float:
        """Centre-to-centre distance between neighbouring lanes."""
        return self.width + self.separation

    @property
    def clearance(self) -> float:
        """Distance from a lane's centre to a bounding box it passes."""
        return self.width / 2 + self.separation

    @property
    def corner_clearance(self) -> float:
        """The same distance for a lane that also turns at a corner of the box.

        A bend cuts its corner, so the lane has to pass both edges further out
        to stay `clearance` away from the box's corner itself. This is enough for
        a bend that cuts no deeper than a quarter circle, as the built-in ones.
        A deeper one, such as a 45 degree chamfer, passes closer.
        """
        diagonal = self.clearance + (math.sqrt(2) - 1) * self.leg
        return max(self.clearance, diagonal / math.sqrt(2))


def _first_slot(positions: list[float], pitch: float, bends: float) -> float:
    """The first of the slots, `pitch` apart, that sorted `positions` take.

    The row is centred on the middle of the positions, which runs the middle one
    of an odd number straight and gives the middle two of an even number equal
    jogs. A jog takes two bends, so one shorter than `bends` cannot be routed:
    the row then moves by the least that leaves every position straight or with
    room for its bends. Moving the row until the smallest jog is `bends` always
    does, so there is always such a position.
    """
    half = len(positions) // 2
    centred = _snap(
        (positions[half] + positions[~half]) / 2 - (len(positions) - 1) / 2 * pitch
    )
    # The first slot that would run each position straight.
    straight = [position - i * pitch for i, position in enumerate(positions)]

    tol = _tolerance()

    def fits(first: float) -> bool:
        jogs = [abs(first - other) for other in straight]
        return all(jog <= tol or jog >= bends - tol for jog in jogs)

    moved = [_snap(other + jog) for other in straight for jog in (0.0, bends, -bends)]
    moved.sort(key=lambda first: abs(first - centred))
    return next(first for first in (centred, *moved) if fits(first))


def _check_width(port: Port, owner: str, width: float) -> None:
    """Raise `ValueError` when `port` is not as wide as `width`."""
    if abs(port.width - width) > _tolerance():
        raise ValueError(
            f"port {port.name!r} of {owner!r} is {port.width:g} um wide and the "
            f"cross-section is {width:g} um wide. Taper the port or pass a "
            "matching cross_section"
        )


def _leg_reserve_length(leg: float) -> float:
    """Round a bend leg length up to the active grid with one database unit of margin."""
    if leg <= 0:
        return 0.0
    return _snap(_ceil_grid(leg) + _gdsf.dbu())


def _leg_reserve(hands: _BendHands) -> float:
    """The leg length a bend consumes, with one database unit of margin.

    The two ends of a bend and its two hands can take different lengths: lanes
    turn both ways, so the longest one is kept on every leg. Ports can lie
    between grid points, and a corner next to one is rounded to the grid: one
    more unit keeps the bend from coming out short.
    """
    return _leg_reserve_length(max(*hands.left.arms, *hands.right.arms))


def _materializer_leg(
    materializer: object,
    xs: gf.CrossSection,
    radius: float | None,
) -> float:
    """Corner reserve for a custom materializer, in um.

    Uses an explicit `radius` when given, else `materializer.properties['bend']`
    (taking the longest arm across both hands), else the cross-section radius.
    """
    if not (callable(materializer) or isinstance(materializer, Mapping)):
        raise TypeError(f"not a materializer: {materializer!r}")
    if radius is not None:
        return _leg_reserve_length(radius)
    props = getattr(materializer, "properties", None)
    if isinstance(props, Mapping) and "bend" in props:
        left, right = _planning.resolve_bend_handed(None, props)
        return _leg_reserve_length(max(*left, *right))
    return _leg_reserve_length(_default_radius(xs, None))
