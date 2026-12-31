"""Joint Manhattan lane planning, independent of cell resolution and placement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

import gdsfactory as gf
from gdsfactory._gdsf import Bounds
from gdsfactory._planning import (
    ErrorSpine,
    NoRoute,
    length,
    optional_length,
    pairs_list,
    resolve_bend,
    resolve_length,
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


def _left(vector: np.ndarray) -> np.ndarray:
    return np.array([-vector[1], vector[0]])


def _cut(
    p: np.ndarray, d: np.ndarray, q: np.ndarray, e: np.ndarray
) -> tuple[float, float] | None:
    det = d[0] * -e[1] - d[1] * -e[0]
    if abs(det) < 1e-12:
        return None
    rhs = q - p
    t = (rhs[0] * -e[1] - rhs[1] * -e[0]) / det
    u = (d[0] * rhs[1] - d[1] * rhs[0]) / det
    return t, u


def _offset_polyline(
    points: Sequence[np.ndarray] | np.ndarray, offset: float
) -> list[np.ndarray]:
    """Shift ``points`` by ``offset`` to the left of travel."""
    pts = [np.asarray(p, dtype=float) for p in points]
    edges = []
    for a, b in zip(pts, pts[1:]):
        d = b - a
        d = d / np.hypot(*d)
        shift = _left(d) * offset
        edges.append((a + shift, b + shift, d))
    result = [edges[0][0]]
    for (a1, _, d1), (a2, _, d2) in zip(edges, edges[1:]):
        hit = _cut(a1, d1, a2, d2)
        result.append(a2 if hit is None else a1 + hit[0] * d1)
    result.append(edges[-1][1])
    return result


def _lane_offsets(widths: Sequence[float], spacings: Sequence[float]) -> list[float]:
    """Lane offsets left of the corridor backbone, leftmost first."""
    total = sum(widths) + sum(spacings)
    x = -total / 2
    offsets = []
    for width, spacing in zip(widths, spacings):
        x += width / 2 + spacing / 2
        offsets.append(-x)
        x += spacing / 2 + width / 2
    return offsets


def waypoint_lanes(
    pairs: Sequence[tuple[gf.Port | SimpleNamespace, gf.Port | SimpleNamespace]],
    waypoints: np.ndarray,
    separation: float,
    radius: float,
    width: float | None = None,
    sort_ports: bool = False,
    *,
    start_straight: float = 0.0,
    end_straight: float = 0.0,
    pitch_dbu: int | None = None,
    bboxes: Sequence[_Box] = (),
    collect_errors: bool = False,
) -> list[tuple[int, int, NDArray[np.float64] | None, str | None]]:
    """Plan one lane per pair through a shared corridor of ``waypoints``.

    Returns ``(start_index, end_index, points, error)`` tuples in start-port
    order. ``separation`` is the edge gap added to lane widths (matching
    ``route_smart``). The modern planner supplies a uniform ``pitch_dbu``;
    legacy callers keep their floating-point, variable-width offsets.
    """
    if pitch_dbu is not None:
        waypoints = np.asarray([(_dbu(x), _dbu(y)) for x, y in waypoints])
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

    widths = [
        float(width if width is not None else getattr(pairs[i][0], "width", 0.0) or 0.0)
        for i in sorted(range(len(pairs)), key=rank)
    ]
    count = len(pairs)
    if pitch_dbu is None:
        offsets = _lane_offsets(widths, [separation] * count)
        lanes = [_offset_polyline(corridor, offset) for offset in offsets]
    else:
        # Round the leftmost offset once, not each lane independently: an
        # odd span shifts the whole bundle half a grid step to the right.
        leftmost = (count - 1) * pitch_dbu // 2
        lanes = []
        for i in range(count):
            lane = _offset_polyline(corridor, leftmost - i * pitch_dbu)
            lanes.append([np.array([_um(round(x)), _um(round(y))]) for x, y in lane])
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
    dbu_widths = [_dbu(w) for w in widths]
    dbu_radius = _dbu(radius)
    dbu_sep = _dbu(separation)
    fan_in = route_smart(
        [a for a, _ in pairs],
        heads,
        widths=dbu_widths,
        bend90_radius=dbu_radius,
        separation=dbu_sep,
        starts=[_dbu(start_straight)] * count,
        ends=[0] * count,
        bboxes=bboxes,
        sort_ports=True,
        group_by_boxes=False,
        collect_errors=collect_errors,
    )
    start_of = {router.end_index: router for router in fan_in}
    if sort_ports:
        fan_out = route_smart(
            [b for _, b in pairs],
            tails,
            widths=dbu_widths,
            bend90_radius=dbu_radius,
            separation=dbu_sep,
            starts=[_dbu(end_straight)] * count,
            ends=[0] * count,
            bboxes=bboxes,
            sort_ports=True,
            group_by_boxes=False,
            collect_errors=collect_errors,
        )
        end_of = {router.end_index: router for router in fan_out}
        ends = {lane: end_of[lane].start_index for lane in range(count)}
    else:
        ends = {lane: start_of[lane].start_index for lane in range(count)}
        fan_out = route_smart(
            [pairs[ends[lane]][1] for lane in range(count)],
            tails,
            widths=dbu_widths,
            bend90_radius=dbu_radius,
            separation=dbu_sep,
            starts=[_dbu(end_straight)] * count,
            ends=[0] * count,
            bboxes=bboxes,
            sort_ports=False,
            collect_errors=collect_errors,
        )
        end_of = {router.end_index: router for router in fan_out}

    def um(router: _Router) -> list[tuple[float, float]]:
        return [(_um(x), _um(y)) for x, y in router.start.pts]

    planned: list[tuple[int, int, NDArray[np.float64] | None, str | None]] = []
    for lane in range(count):
        in_router = start_of[lane]
        out_router = end_of[lane]
        err = in_router.error or out_router.error
        if err is not None:
            planned.append((in_router.start_index, ends[lane], None, err))
            continue
        head = um(in_router)
        tail = um(out_router)[::-1]
        raw = np.vstack([head[:-1], *middles[lane], tail[1:]]).astype(np.float64)
        # Drop duplicate and collinear interior points so corner-only passes
        # and bends_and_straights see true 90-degree corners.
        cleaned: list[tuple[float, float]] = []
        for pt in raw:
            xy = (float(pt[0]), float(pt[1]))
            if not cleaned or (
                abs(xy[0] - cleaned[-1][0]) > 1e-9 or abs(xy[1] - cleaned[-1][1]) > 1e-9
            ):
                cleaned.append(xy)
        idx = 1
        while idx + 1 < len(cleaned):
            ax, ay = cleaned[idx - 1]
            bx, by = cleaned[idx]
            cx, cy = cleaned[idx + 1]
            if abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) < 1e-9:
                cleaned.pop(idx)
                idx = max(1, idx - 1)
            else:
                idx += 1
        pts = np.asarray(cleaned, dtype=np.float64)
        planned.append((in_router.start_index, ends[lane], pts, None))
    return sorted(planned, key=lambda one: one[0])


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


def _parse_waypoints(waypoints: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(waypoints, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or not np.isfinite(arr).all():
        raise ValueError("waypoints must be a finite (N, 2) array of points")
    deduped = [arr[0]] if len(arr) else []
    for pt in arr[1:]:
        if np.hypot(*(pt - deduped[-1])) > 1e-9:
            deduped.append(pt)
    if len(deduped) < 2:
        raise ValueError("waypoints must hold at least two distinct points")
    for p, q in zip(deduped, deduped[1:]):
        if abs(p[0] - q[0]) > 1e-9 and abs(p[1] - q[1]) > 1e-9:
            raise ValueError("bundle waypoints must form axis-aligned segments")
    return np.asarray(deduped, dtype=np.float64)


def bundle(
    pairs: Sequence[tuple[gf.Port, gf.Port]],
    *,
    bend: object = None,
    separation: float | None = None,
    width: float | None = None,
    start_straight: float = 0.0,
    end_straight: float = 0.0,
    bboxes: Sequence[gt.BoundingBox] | None = (),
    waypoints: ArrayLike | None = None,
    properties: Mapping[str, object] | None = None,
) -> list[gf.Spine | ErrorSpine]:
    """Plan Manhattan lanes jointly, without changing the given connections.

    ``bend`` reserves a 90° corner allowance (scalar or ``(entry, exit)`` in
    µm); when omitted it falls back to ``properties['bend']`` (or ``0``).
    ``separation`` and ``properties['spacing']`` are lower bounds on the
    centre pitch in µm (3 µm if both are omitted). ``width`` sets the run
    width (falling back to ``properties['width']``, then the widest involved
    port). ``bboxes`` extend the start and end banks; they do not provide
    general obstacle avoidance. ``waypoints`` guides the bundle through an
    axis-aligned corridor of parallel lanes. Use ``sort_ports`` first to
    re-pair the banks explicitly. Unroutable lanes return ``ErrorSpine``.
    """
    ports = pairs_list(pairs)
    arms = resolve_bend(bend, properties)
    resolved_width = resolve_length(width, "width", properties)
    spacing = optional_length(properties, "spacing")
    start = length(start_straight, "start_straight", allow_zero=True)
    end = length(end_straight, "end_straight", allow_zero=True)
    corridor = None if waypoints is None else _parse_waypoints(waypoints)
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
    if resolved_width is None:
        resolved_width = max((p.width for pair in active for p in pair), default=0.0)
    # The joint solver adds the run width to its edge gap. Reserve the
    # larger arm at both ends of each turn; never shorten lanes separately.
    pitch = max(separation, spacing or 0.0, resolved_width)
    if corridor is not None and active:
        planned = waypoint_lanes(
            active,
            corridor,
            separation=pitch - resolved_width,
            radius=max(arms),
            width=resolved_width,
            sort_ports=False,
            start_straight=start,
            end_straight=end,
            pitch_dbu=_dbu(pitch),
            bboxes=_boxes(bboxes),
            collect_errors=True,
        )
        for start_idx, _end_idx, points, err in planned:
            i = indices[start_idx]
            a, b = ports[i]
            if err is not None or points is None:
                results[i] = ErrorSpine(a, b, err or "No route through waypoints")
                continue
            try:
                validate_points(a, b, points, arms, start, end)
            except NoRoute as error:
                results[i] = ErrorSpine(a, b, str(error))
            else:
                results[i] = gf.Spine(points, a, b)
    else:
        routers = plan_lanes(
            active,
            widths=[resolved_width] * len(active),
            radius=max(arms),
            gap=pitch - resolved_width,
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
