"""Joint Manhattan lane planning, independent of cell resolution and placement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

import gdsfactory as gf
from gdsfactory._gdsf import Bounds
from gdsfactory._planning import (
    ErrorSpine,
    NoRoute,
    bend_arms,
    length,
    optional_length,
    pairs_list,
)

from ._manhattan import check_ports, validate_points
from ._smart import _Box, _Router, ordered_banks, route_smart
from ._trans import _dbu, _Trans, _trans_of, _um

if TYPE_CHECKING:
    import gdsfactory.typings as gt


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
    ports: list[gf.Port | SimpleNamespace],
    angles: float | Sequence[float] | None,
    name: str,
) -> list[_Trans]:
    """Each port's transform, its exit direction overridden by `angles` (a
    single angle for every port, or one per port), as kfactory's
    `start_angles`/`end_angles`."""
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


def plan_lanes(
    pairs: Sequence[tuple[gf.Port | SimpleNamespace, gf.Port | SimpleNamespace]],
    *,
    widths: Sequence[float],
    radius: float,
    gap: float,
    start_straight_length: float,
    end_straight_length: float,
    bboxes: Sequence[gt.BoundingBox] | None,
    sort_ports: bool = False,
    start_angles: float | Sequence[float] | None = None,
    end_angles: float | Sequence[float] | None = None,
    collect_errors: bool = False,
) -> list[_Router]:
    """Plan one floorplan in µm, keeping original port indices for each lane."""
    return route_smart(
        _angled([a for a, _ in pairs], start_angles, "start_angles"),
        _angled([b for _, b in pairs], end_angles, "end_angles"),
        widths=[_dbu(w) for w in widths],
        bend90_radius=_dbu(radius),
        separation=_dbu(gap),
        starts=[_dbu(start_straight_length)] * len(pairs),
        ends=[_dbu(end_straight_length)] * len(pairs),
        bboxes=_boxes(bboxes),
        sort_ports=sort_ports,
        collect_errors=collect_errors,
    )


def lane_points(router: _Router) -> NDArray[np.float64]:
    """The complete lane in travel order, in µm."""
    return np.asarray([(_um(x), _um(y)) for x, y in router.start.pts], dtype=np.float64)


def sort_ports(
    pairs: Sequence[tuple[gf.Port, gf.Port]],
) -> list[tuple[gf.Port, gf.Port]]:
    """Sort the two banks independently and return new pairs. This changes connectivity."""
    ports = pairs_list(pairs)
    starts = {_trans_of(a): a for a, _ in ports}
    ends = {_trans_of(b): b for _, b in ports}
    left, right = ordered_banks(list(starts), list(ends))
    return [(starts[a], ends[b]) for a, b in zip(left, right, strict=True)]


def bundle(
    pairs: Sequence[tuple[gf.Port, gf.Port]],
    *,
    properties: Mapping[str, object] | None = None,
    separation: float | None = None,
    start_straight_length: float = 0.0,
    end_straight_length: float = 0.0,
    bboxes: Sequence[gt.BoundingBox] | None = (),
) -> list[gf.Spine | ErrorSpine]:
    """Plan Manhattan lanes jointly, without changing the given connections.

    ``separation`` and ``properties['spacing']`` are lower bounds on the
    centre pitch in µm (3 µm if both are omitted). The run width defaults
    to the widest port involved. ``bboxes`` extend the start and end banks;
    they do not provide general obstacle avoidance. Use ``sort_ports`` first
    to re-pair the banks explicitly. Unroutable lanes return ``ErrorSpine``.
    """
    ports = pairs_list(pairs)
    arms = bend_arms(properties)
    width = optional_length(properties, "width")
    spacing = optional_length(properties, "spacing")
    start = length(start_straight_length, "start_straight_length", allow_zero=True)
    end = length(end_straight_length, "end_straight_length", allow_zero=True)
    if separation is None:
        separation = spacing if spacing is not None else 3.0
    else:
        separation = length(separation, "separation", allow_zero=True)
    results: dict[int, gf.Spine | ErrorSpine] = {}
    indices = []
    for i, (a, b) in enumerate(ports):
        try:
            check_ports(a, b)
        except NoRoute as error:
            results[i] = ErrorSpine(a, b, str(error))
        else:
            indices.append(i)
    active = [ports[i] for i in indices]
    if width is None:
        width = max((p.width for pair in active for p in pair), default=0.0)
    # The joint solver adds the run width to its edge gap. Reserve the
    # larger arm at both ends of each turn; never shorten lanes separately.
    pitch = max(separation, spacing or 0.0, width)
    routers = plan_lanes(
        active,
        widths=[width] * len(active),
        radius=max(arms),
        gap=pitch - width,
        start_straight_length=start,
        end_straight_length=end,
        bboxes=bboxes,
        collect_errors=True,
    )
    for router in routers:
        i = indices[router.start_index]
        a, b = ports[i]
        if router.error is not None:
            results[i] = ErrorSpine(a, b, router.error)
            continue
        points = lane_points(router)
        try:
            validate_points(a, b, points, arms, start, end)
        except NoRoute as error:
            results[i] = ErrorSpine(a, b, str(error))
        else:
            results[i] = gf.Spine(points, a, b)
    return [results[i] for i in range(len(ports))]
