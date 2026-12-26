"""Dubins paths between oriented points, independent of profile and placement."""

from __future__ import annotations

import math as m
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from gdsfactory._planning import NoRoute

if TYPE_CHECKING:
    import gdsfactory as gf


def _dubins_pose(
    end: gf.Port | tuple[float, float, float], *, inward: bool
) -> tuple[float, float, float]:
    """A port or tuple as dubins `(x, y, travel_angle_degrees)`."""
    if isinstance(end, tuple):
        x, y, angle = end
        return float(x), float(y), float(angle)
    x, y = (float(value) for value in end.center)
    angle = float(end.orientation)
    if inward:
        angle = (angle + 180.0) % 360.0
    return x, y, angle


def _dubins_spine_points(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    segments: Sequence[tuple[str, float, float]],
    *,
    max_turn: float = m.pi / 2,
) -> np.ndarray:
    """Turn Dubins segment instructions into the corners of a sharp spine.

    A circular arc's entry and exit tangent lines meet at its corner; placing
    an all-angle bend there with the arc's radius draws the arc, and a
    straight between two corners is the straight leg between their bends.
    Each arc is split into at most quarter-turn pieces so its turn stays below
    180 degrees and its tangent lines always meet.
    """
    sx, sy, syaw = start
    ex, ey, _ = end
    heading = m.radians(syaw)
    pos = np.array([sx, sy], dtype=np.float64)
    points: list[np.ndarray] = [pos.copy()]

    def left_normal(angle: float) -> np.ndarray:
        return np.array([-m.sin(angle), m.cos(angle)], dtype=np.float64)

    def corner(p0: np.ndarray, h0: float, p1: np.ndarray, h1: float) -> np.ndarray:
        d0 = np.array([m.cos(h0), m.sin(h0)], dtype=np.float64)
        d1 = np.array([m.cos(h1), m.sin(h1)], dtype=np.float64)
        det = d0[0] * -d1[1] - d0[1] * -d1[0]
        if abs(det) < 1e-12:
            raise ValueError("Dubins arc has parallel end tangents")
        rhs = p1 - p0
        t = (rhs[0] * -d1[1] - rhs[1] * -d1[0]) / det
        return p0 + t * d0

    for mode, length, radius in segments:
        if length <= 1e-12:
            continue
        mode = mode.upper()
        if mode == "S":
            pos = pos + length * np.array(
                [m.cos(heading), m.sin(heading)], dtype=np.float64
            )
            continue
        if mode not in ("L", "R") or radius <= 0:
            raise ValueError(f"invalid Dubins segment ({mode!r}, {length}, {radius})")
        sign = 1.0 if mode == "L" else -1.0
        delta = length / radius
        pieces = max(1, m.ceil(abs(delta) / max_turn - 1e-12))
        step = delta / pieces
        for _ in range(pieces):
            h0 = heading
            p0 = pos.copy()
            center = p0 + sign * radius * left_normal(h0)
            h1 = h0 + sign * step
            p1 = center - sign * radius * left_normal(h1)
            points.append(corner(p0, h0, p1, h1))
            pos, heading = p1, h1

    points.append(np.array([ex, ey], dtype=np.float64))
    deduped = [points[0]]
    for point in points[1:]:
        if float(np.hypot(*(point - deduped[-1]))) > 1e-9:
            deduped.append(point)
    if len(deduped) == 1:
        deduped.append(deduped[0].copy())
    return np.asarray(deduped, dtype=np.float64)


def mod_to_pi(angle: float) -> float:
    """Normalize an angle to the range `[0, 2*pi)`."""
    return angle - 2.0 * m.pi * m.floor(angle / 2.0 / m.pi)


def pi_to_pi(angle: float) -> float:
    """Constrain an angle to the range `[-pi, pi]`."""
    while angle >= m.pi:
        angle = angle - 2.0 * m.pi
    while angle <= -m.pi:
        angle = angle + 2.0 * m.pi
    return angle


def general_planner(
    planner: str, alpha: float, beta: float, d: float
) -> tuple[list[float], list[str], float] | None:
    """The optimal path between two points for one Dubins planner."""
    sa = m.sin(alpha)
    sb = m.sin(beta)
    ca = m.cos(alpha)
    cb = m.cos(beta)
    c_ab = m.cos(alpha - beta)
    mode = list(planner)
    planner_uc = planner.upper()

    if planner_uc == "LSL":
        tmp0 = d + sa - sb
        p_squared = 2 + (d * d) - (2 * c_ab) + (2 * d * (sa - sb))
        if p_squared < 0:
            return None
        tmp1 = m.atan2((cb - ca), tmp0)
        t = mod_to_pi(-alpha + tmp1)
        p = m.sqrt(p_squared)
        q = mod_to_pi(beta - tmp1)
    elif planner_uc == "RSR":
        tmp0 = d - sa + sb
        p_squared = 2 + (d * d) - (2 * c_ab) + (2 * d * (sb - sa))
        if p_squared < 0:
            return None
        tmp1 = m.atan2((ca - cb), tmp0)
        t = mod_to_pi(alpha - tmp1)
        p = m.sqrt(p_squared)
        q = mod_to_pi(-beta + tmp1)
    elif planner_uc == "LSR":
        p_squared = -2 + (d * d) + (2 * c_ab) + (2 * d * (sa + sb))
        if p_squared < 0:
            return None
        p = m.sqrt(p_squared)
        tmp2 = m.atan2((-ca - cb), (d + sa + sb)) - m.atan2(-2.0, p)
        t = mod_to_pi(-alpha + tmp2)
        q = mod_to_pi(-mod_to_pi(beta) + tmp2)
    elif planner_uc == "RSL":
        p_squared = (d * d) - 2 + (2 * c_ab) - (2 * d * (sa + sb))
        if p_squared < 0:
            return None
        p = m.sqrt(p_squared)
        tmp2 = m.atan2((ca + cb), (d - sa - sb)) - m.atan2(2.0, p)
        t = mod_to_pi(alpha - tmp2)
        q = mod_to_pi(beta - tmp2)
    elif planner_uc == "RLR":
        tmp_rlr = (6.0 - d * d + 2.0 * c_ab + 2.0 * d * (sa - sb)) / 8.0
        if abs(tmp_rlr) > 1.0:
            return None
        p = mod_to_pi(2 * m.pi - m.acos(tmp_rlr))
        t = mod_to_pi(alpha - m.atan2(ca - cb, d - sa + sb) + mod_to_pi(p / 2.0))
        q = mod_to_pi(alpha - beta - t + mod_to_pi(p))
    elif planner_uc == "LRL":
        tmp_lrl = (6.0 - d * d + 2 * c_ab + 2 * d * (-sa + sb)) / 8.0
        if abs(tmp_lrl) > 1:
            return None
        p = mod_to_pi(2 * m.pi - m.acos(tmp_lrl))
        t = mod_to_pi(-alpha - m.atan2(ca - cb, d + sa - sb) + p / 2.0)
        q = mod_to_pi(mod_to_pi(beta) - alpha - t + mod_to_pi(p))
    else:
        raise ValueError(f"Invalid planner: {planner}")

    path = [t, p, q]
    for i in [0, 2]:
        if planner[i].islower():
            path[i] = (2 * m.pi) - path[i]
    return (path, mode, sum(map(abs, path)))


def dubins_path(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    radius: float,
) -> list[tuple[str, float, float]]:
    """Return (mode, length, radius) segments between (x, y, heading in degrees) poses."""
    (sx, sy, syaw) = start
    (ex, ey, eyaw) = end
    syaw = m.radians(syaw)
    eyaw = m.radians(eyaw)

    ex = ex - sx
    ey = ey - sy
    lex = m.cos(syaw) * ex + m.sin(syaw) * ey
    ley = -m.sin(syaw) * ex + m.cos(syaw) * ey
    leyaw = eyaw - syaw
    d = m.sqrt(lex**2.0 + ley**2.0) / radius
    theta = mod_to_pi(m.atan2(ley, lex))
    alpha = mod_to_pi(-theta)
    beta = mod_to_pi(leyaw - theta)

    bcost = float("inf")
    best = None
    for planner in ["LSL", "RSR", "LSR", "RSL", "RLR", "LRL"]:
        solution = general_planner(planner, alpha, beta, d)
        if solution is None:
            continue
        path, mode, cost = solution
        if cost < bcost:
            best = (path, mode)
            bcost = cost
    if best is None:
        raise NoRoute("no Dubins path found")
    path, mode = best
    return list(
        zip(mode, [path[0] * radius, path[1] * radius, path[2] * radius], [radius] * 3)
    )
