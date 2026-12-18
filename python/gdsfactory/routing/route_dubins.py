"""gdsfactory10's mirror of gdsfactory9's ``routing/route_dubins.py``.

The Dubins planner is pure math and ported as-is; placement re-models
kfactory's all-angle route by placing the bend/straight cell factories the
project provides (through the store) and returning the references.
"""

from __future__ import annotations

import math as m
from math import cos, radians, sin
from typing import TYPE_CHECKING, Annotated

from gdsfactory._migration import MirrorTypeDivergence, mirrors

if TYPE_CHECKING:
    from gdsfactory._gdsf import Component
    from gdsfactory.component import Instance
    from gdsfactory.routing.route_bundle import Route as PlacedRoute
    from gdsfactory.typings import CrossSectionSpec, Port


__all__ = ["dubins_path", "place_dubins_path", "route_dubins"]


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


@mirrors("gdsfactory.routing.route_dubins.dubins_path_length")
def dubins_path_length(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    xs: CrossSectionSpec,
) -> float:
    """The length of a Dubins path, as gdsfactory9's.

    Args:
        start: Start.
        end: End.
        xs: Cross-section object.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.route_dubins import dubins_path_length

        round(float(dubins_path_length((0.0, 0.0, 0.0), (30.0, 20.0, 0.0), gf.cross_section.strip())), 2)
        ```
    """
    (sx, sy, syaw) = start
    (ex, ey, _) = end
    syaw = m.radians(syaw)
    ex = ex - sx
    ey = ey - sy
    lex = m.cos(syaw) * ex + m.sin(syaw) * ey
    ley = -m.sin(syaw) * ex + m.cos(syaw) * ey
    return m.sqrt(lex**2.0 + ley**2.0)


def linear(
    start: tuple[float, float], end: tuple[float, float], steps: int
) -> tuple[list[object], list[object]]:
    """Points on the line between `start` and `end`, as gdsfactory9's."""
    start_x, start_y = start[0], start[1]
    dx = (end[0] - start_x) / steps
    dy = (end[1] - start_y) / steps
    return (
        [start_x + i * dx for i in range(steps + 1)],
        [start_y + i * dy for i in range(steps + 1)],
    )


def arrow_orientation(angle: float) -> tuple[float, float]:
    """The `(x, y)` offsets orienting an arrow at `angle`, as gdsfactory9's."""
    rad = radians(angle)
    return cos(rad), sin(rad)


@mirrors(
    "gdsfactory.routing.route_dubins.dubins_path",
    adds=("radius",),
)
def dubins_path(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    cross_section: CrossSectionSpec,
    radius: float | None = None,
) -> list[tuple[str, float, float]]:
    """The Dubins path between two points, as gdsfactory9's.

    Args:
        start: Start.
        end: End.
        cross_section: Cross-section specification.
        radius: Bend radius in um.

    Returns:
        Result of type `list[tuple[str, float, float]]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.route_dubins import dubins_path

        sol = dubins_path((0.0, 0.0, 0.0), (30.0, 20.0, 0.0), gf.cross_section.strip())
        len(sol)
        ```
    """
    from gdsfactory.pdk import get_cross_section

    get_cross_section(cross_section)  # Validate the requested profile.
    (sx, sy, syaw) = start
    (ex, ey, eyaw) = end
    syaw = m.radians(syaw)
    eyaw = m.radians(eyaw)
    c = 10.0 if radius is None else radius
    if c is None:
        raise ValueError("Cross-section radius is None")

    ex = ex - sx
    ey = ey - sy
    lex = m.cos(syaw) * ex + m.sin(syaw) * ey
    ley = -m.sin(syaw) * ex + m.cos(syaw) * ey
    leyaw = eyaw - syaw
    d = m.sqrt(lex**2.0 + ley**2.0) / c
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
        raise ValueError("no Dubins path found")
    path, mode = best
    return list(zip(mode, [path[0] * c, path[1] * c, path[2] * c], [c] * 3))


@mirrors(
    "gdsfactory.routing.route_dubins.place_dubins_path",
    type_divergence={
        "return": "gdsfactory10 returns list[Instance] instead of gdsfactory9's list[kf.VInstance]",
    },
)
def place_dubins_path(
    component: Component,
    xs: CrossSectionSpec,
    port1: Port,
    solution: list[tuple[str, float, float]],
) -> Annotated[
    list[Instance],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[Instance] instead of gdsfactory9's list[kf.VInstance]"
    ),
]:
    """Place the Dubins path's bends and straights, as gdsfactory9's.

    Re-modeled: the bend/straight cells come from the project's store, and the
    references are returned (gdsfactory10 has no kfactory `VInstance`).

    Args:
        component: component to add the route to.
        xs: cross-section.
        port1: input port.
        solution: Dubins path solution.

    Returns:
        [type_divergence: gdsfactory10 returns list[Instance] instead of gdsfactory9's list[kf.VInstance]] Result of type `list[Instance]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.route_dubins import dubins_path, place_dubins_path

        c = gf.Component()
        s1 = c << gf.components.straight(length=5)
        xs = gf.cross_section.strip()
        sol = dubins_path((s1.ports["o2"].x, s1.ports["o2"].y, 0.0), (35.0, 20.0, 0.0), xs)
        place_dubins_path(c, xs, s1.ports["o2"], sol)
        c.plot()
        ```
    """
    from gdsfactory._resolve import get_component

    current_position = port1
    instances = []
    for mode, length, radius in solution:
        if mode in ("L", "R"):
            arc_angle = 180 * length / (m.pi * radius)
            if mode == "R":
                arc_angle = -arc_angle
            bend = component.add_ref_off_grid(
                get_component(
                    "bend_circular", angle=arc_angle, radius=radius, cross_section=xs
                )
            )
            bend.connect("o1", current_position)
            current_position = bend.ports["o2"]
            instances.append(bend)
        elif mode == "S":
            straight = component.add_ref_off_grid(
                get_component("straight_all_angle", length=length, cross_section=xs)
            )
            straight.connect("o1", current_position)
            current_position = straight.ports["o2"]
            instances.append(straight)
        else:
            raise ValueError(f"Invalid mode: {mode}")
    return instances


@mirrors(
    "gdsfactory.routing.route_dubins.route_dubins",
    type_divergence={
        "return": "gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's OpticalAllAngleRoute",
    },
    adds=("radius",),
)
def route_dubins(
    component: Component,
    port1: Port,
    port2: Port,
    cross_section: CrossSectionSpec,
    radius: float | None = None,
) -> Annotated[
    PlacedRoute,
    MirrorTypeDivergence(
        "gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's OpticalAllAngleRoute"
    ),
]:
    """Route between two ports using Dubins paths, as gdsfactory9's.

    Re-modeled: returns the placed references (gdsfactory10 has no kfactory all-angle
    route type); the bend/straight cells come from the project's store.

    Args:
        component: component to add the route to.
        port1: input port.
        port2: output port.
        cross_section: cross-section.
        radius: Bend radius in um.

    Returns:
        [type_divergence: gdsfactory10 returns a Spine route (length in um; gdsfactory9's length is route_length) instead of gdsfactory9's OpticalAllAngleRoute] Result of type `Route`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.route_dubins import route_dubins

        c = gf.Component()
        s1 = c << gf.components.straight(length=5)
        s2 = c << gf.components.straight(length=5)
        s2.move((40, 25))
        route_dubins(c, s1.ports["o2"], s2.ports["o1"], gf.cross_section.strip())
        c.plot()
        ```
    """
    from gdsfactory.pdk import get_cross_section

    x1, y1 = port1.center
    angle1 = float(port1.orientation)
    x2, y2 = port2.center
    angle2 = (float(port2.orientation) + 180) % 360
    xs = get_cross_section(cross_section)
    path = dubins_path(
        start=(x1, y1, angle1), end=(x2, y2, angle2), cross_section=xs, radius=radius
    )
    refs = place_dubins_path(component, xs, port1, solution=path)
    if refs:
        component.record_route_connect(refs[-1].ports["o2"], port2)
    else:
        component.record_route_connect(port1, port2)
    # gdsfactory's `route_dubins` returns a route carrying its placed
    # references and length; gdsfactory10's is the spine view with them attached.

    from .route_bundle import _route

    points = [(x1, y1)]
    for ref in refs:
        points.append(tuple(ref.ports[0].center))
        points.append(tuple(ref.ports[-1].center))
    points.append((x2, y2))
    return _route(
        port1,
        port2,
        points,
        instances=tuple(refs),
        _length=float(
            sum(ref.cell.info["length"] for ref in refs if "length" in ref.cell.info)
        ),
        n_bend90=sum(1 for ref in refs if "bend" in ref.cell.name),
    )
