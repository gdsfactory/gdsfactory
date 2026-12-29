"""Pure-Python geometry for the demo's cells.

gdsfactory9 gets these from numpy, scipy and `gf.path`; they were written out
here before the demo could use numpy and mostly stay so: point
sequences, the circular arc and Euler (clothoid) bends of `gf.path`, Bezier
curves, and `sweep`, which draws a cross-section along a curve the way
`Path.extrude` does, with exact end angles. The TOPIC bend and the adiabatic
transition need standard numerics, so they use numpy through
the routines in `_numerics`.
"""

import math
from collections import Counter
from collections.abc import Callable, Sequence
from functools import lru_cache
from itertools import pairwise

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory._gdsf import _snap_width
from gdsfactory._gdsf import extrude as _extrude
from gdsfactory._resolve import _rehydrate
from gdsfactory.component_functions import _numerics

# gdsfactory's generic PDK: one bend point per 20 nm of arc, and never more
# than 5 degrees between two points.
BEND_POINTS_DISTANCE = 0.02
MAX_DEGREES_PER_BEND_POINT = 5.0
# Below this many points, numpy's call overhead outweighs the loop.
_VECTORIZE_MIN_POINTS = 64
_DISTINCT_TOLERANCE = 1e-9


def linspace(start: float, stop: float, num: int) -> list[float]:
    """`num` evenly spaced values from `start` to `stop`, both included."""
    if num <= 0:
        return []
    if num == 1:
        return [float(start)]
    step = (stop - start) / (num - 1)
    values = [start + step * i for i in range(num)]
    values[-1] = float(stop)
    return values


def rotate(
    points: Sequence[tuple[float, float]], angle: float
) -> list[tuple[float, float]]:
    """`points` rotated by `angle` degrees about the origin."""
    if angle == 0:
        return list(points)
    radians = math.radians(angle)
    cos, sin = math.cos(radians), math.sin(radians)
    return [(x * cos - y * sin, x * sin + y * cos) for x, y in points]


def require_bend_radius(radius: float | None) -> float:
    """A profile constrains a bend's radius; it does not choose one."""
    if radius is None:
        raise ValueError(
            "radius=None is not a bend radius; omit radius for the 10 um default "
            "or pass an explicit radius in um"
        )
    return radius


def bend_npoints(angle: float, radius: float) -> int:
    """gdsfactory9's default point count for a bend through `angle` degrees."""
    npoints = int(abs(angle) / 360 * radius / BEND_POINTS_DISTANCE / 2)
    floor = math.ceil(abs(angle) / MAX_DEGREES_PER_BEND_POINT) + 1
    return max(npoints, floor, 2)


def port_orientation(angle: float) -> float:
    """A port orientation as gdsfactory9 stores one: rounded to 8 decimals and
    wrapped into [0, 360). kfactory does this when a port is added, so a turn
    that floating point left a sliver short of a full circle (359.99999999999994)
    comes back to 0, where a bare `% 360` would keep the sliver."""
    return round(angle, 8) % 360


def arc(
    radius: float, angle: float, npoints: int | None = None
) -> list[tuple[float, float]]:
    """A circular arc from the origin heading +x, turning `angle` degrees
    (counter-clockwise when positive): `gf.path.arc` with its default start."""
    npoints = max(int(npoints), 2) if npoints else bend_npoints(angle, radius)
    r = radius if angle >= 0 else -radius
    if npoints < _VECTORIZE_MIN_POINTS:
        cos, sin = math.cos, math.sin
        return [
            (r * cos(t), r * (sin(t) + 1))
            for t in linspace(math.radians(-90), math.radians(angle - 90), npoints)
        ]
    x, y = _arc_xy(r, angle, npoints)
    return list(zip(x.tolist(), y.tolist()))


def _arc_xy(r: float, angle: float, npoints: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(math.radians(-90), math.radians(angle - 90), npoints)
    return r * np.cos(t), r * (np.sin(t) + 1)


def arc_array(radius: float, angle: float) -> np.ndarray:
    """The same samples as arc, in an (n, 2) array."""
    npoints = bend_npoints(angle, radius)
    if npoints < _VECTORIZE_MIN_POINTS:
        return np.asarray(arc(radius, angle, npoints))
    return np.column_stack(_arc_xy(radius if angle >= 0 else -radius, angle, npoints))


def straight_points(length: float, npoints: int = 2) -> list[tuple[float, float]]:
    """`gf.path.straight`: `npoints` along +x over `length`."""
    return [(x, 0.0) for x in linspace(0, length, npoints)]


def path_length(points: Sequence[tuple[float, float]] | np.ndarray) -> float:
    """The length along `points`: the sum of its segment lengths."""
    if (
        isinstance(points, np.ndarray)
        and points.dtype == np.float64
        and points.ndim == 2
        and points.shape[1] == 2
        and len(points) >= _VECTORIZE_MIN_POINTS
    ):
        steps = np.diff(points, axis=0)
        return float(np.hypot(steps[:, 0], steps[:, 1]).sum())
    hypot = math.hypot
    return sum([hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in pairwise(points)])


def join(
    *segments: tuple[Sequence[tuple[float, float]] | np.ndarray, float, float],
) -> tuple[list[tuple[float, float]], float]:
    """`gf.Path` concatenation: each `(points, start_angle, end_angle)`
    segment turned and moved to continue from the end of the ones before,
    its first point dropped. Returns the points and the end angle."""
    points, _, end = segments[0]
    points = list(points)
    for more, start, finish in segments[1:]:
        turn = math.radians(end - start)
        cos, sin = math.cos(turn), math.sin(turn)
        rotated = [(x * cos - y * sin, x * sin + y * cos) for x, y in more]
        dx, dy = points[-1][0] - rotated[0][0], points[-1][1] - rotated[0][1]
        points += [(x + dx, y + dy) for x, y in rotated[1:]]
        end = (finish + end - start) % 360
    return points, end


def _fresnel(t: float) -> tuple[float, float]:
    """`(∫₀ᵗ cos τ² dτ, ∫₀ᵗ sin τ² dτ)` by their power series, which converge to
    machine precision in a few terms for the arguments a bend needs."""
    cos_sum = sin_sum = 0.0
    t2 = t * t
    t4 = t2 * t2
    power = t
    factorial = 1.0
    for n in range(40):
        if n > 0:
            power *= t4
            factorial *= (2 * n - 1) * (2 * n)
        cos_term = power / ((4 * n + 1) * factorial)
        sin_term = power * t2 / ((4 * n + 3) * factorial * (2 * n + 1))
        sign = -1 if n % 2 else 1
        cos_sum += sign * cos_term
        sin_sum += sign * sin_term
        if abs(cos_term) < 1e-18 and abs(sin_term) < 1e-18:
            break
    return cos_sum, sin_sum


def euler_point_counts(p: float, npoints: int) -> tuple[int, int]:
    """How many of `npoints` go to the clothoid and to the circular part of half
    an Euler bend. Each part needs both of its ends, or its turn is lost; at
    `p = 1` there is no circular part. Two points or fewer are a straight line."""
    if npoints <= 2:
        return 0, 2
    # numpy rounds half to even, and so does round().
    num_euler = max(round(2 * p / (p + 1) * npoints), 2)
    num_arc = max(npoints - num_euler, 2) if p < 1 else 0
    return num_euler, num_arc


def euler(
    radius: float,
    angle: float,
    p: float = 0.5,
    use_eff: bool = False,
    npoints: int | None = None,
) -> list[tuple[float, float]]:
    """An Euler bend from the origin heading +x, turning `angle` degrees:
    `gf.path.euler`, point for point. A fraction `p` of the turn is clothoid
    (linearly varying curvature), the rest circular. With `use_eff` the bend
    is scaled so its endpoint matches a circular arc of `radius`; otherwise its
    minimum radius of curvature is `radius`."""
    if not 0 <= p <= 1:
        raise ValueError(f"p must be between 0 and 1, got {p}")
    if p == 0:
        return arc(radius, angle, npoints)
    mirror = angle < 0
    angle = abs(angle)
    alpha = math.radians(angle)
    sp = math.sqrt(p * alpha)
    rp = 1 / math.sqrt(p * alpha)
    # Two points are a straight line: draw one only when asked to.
    npoints = max(int(npoints), 2) if npoints else max(bend_npoints(angle, radius), 3)
    num_euler, num_arc = euler_point_counts(p, npoints)

    xs, ys = [], []
    dx = dy = 0.0
    if num_euler > 0:
        for t in linspace(0, sp / math.sqrt(2), num_euler):
            c, s = _fresnel(t)
            xs.append(math.sqrt(2) * c)
            ys.append(math.sqrt(2) * s)
        quarter = p * alpha / 4
        sinc_quarter = math.sin(quarter) / quarter
        dx = xs[-1] - sp / 2 * sinc_quarter * math.cos(quarter)
        dy = ys[-1] - sp**3 / 8 * sinc_quarter**2
    arc_x, arc_y = [], []
    for a in linspace(p * alpha / 2, alpha / 2, num_arc):
        arc_x.append(rp * math.sin(a) + dx)
        arc_y.append(rp * (1 - math.cos(a)) + dy)
    xs += arc_x[1:]
    ys += arc_y[1:]

    # The second half is the first, mirrored and turned to continue it.
    first = list(zip(xs, ys))
    second = rotate([(x, -y) for x, y in reversed(first)], angle - 180)
    shift = (first[-1][0] - second[0][0], first[-1][1] - second[0][1])
    second = [(x + shift[0], y + shift[1]) for x, y in second]
    # Drop the duplicated junction point, but keep it when the first half is a
    # single point (gdsfactory's `points1[:-1 if len(points1) > 1 else None]`):
    # a 2-point bend is a straight line, and dropping its only point left a
    # 1-point path that `sweep` cannot draw.
    points = (first[:-1] if len(first) > 1 else first) + second

    end_x, end_y = points[-1]
    if abs(180 - angle) < 1e-3:
        reff = end_y / 2
    else:
        reff = end_y - math.tan(math.radians(angle - 90)) * end_x
    scale = radius / reff if use_eff else radius / rp
    points = [(x * scale, y * scale) for x, y in points]
    if mirror:
        points = [(x, -y) for x, y in points]
    return points


@lru_cache(maxsize=16)
def _bezier_weights(n: int, npoints: int) -> tuple[tuple[float, ...], ...]:
    """Bernstein weights for each parameter of an `n`-degree curve; the bend
    optimizer evaluates the same `(n, npoints)` many times."""
    return tuple(
        tuple(math.comb(n, k) * (1 - t) ** (n - k) * t**k for k in range(n + 1))
        for t in linspace(0, 1, npoints)
    )


def bezier(
    control_points: Sequence[tuple[float, float]], npoints: int
) -> list[tuple[float, float]]:
    """`npoints` points along the Bezier curve of `control_points`."""
    weights = _bezier_weights(len(control_points) - 1, npoints)
    if len(control_points) == 4:
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = control_points
        return [
            (
                w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3,
                w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3,
            )
            for w0, w1, w2, w3 in weights
        ]
    points = []
    append = points.append
    for row in weights:
        x = y = 0.0
        for weight, (px, py) in zip(row, control_points):
            x += weight * px
            y += weight * py
        append((x, y))
    return points


def _distinct(
    points: Sequence[tuple[float, float]] | np.ndarray,
    tolerance: float = _DISTINCT_TOLERANCE,
) -> list[tuple[float, float]]:
    """`points` without a repeated consecutive point.

    A zero-length step has no heading (`atan2(0, 0)`), and its `sin_half` is
    zero; gdsfactory9's paths never carry one, and a path of fewer than two
    distinct points draws nothing. The comparison is by `tolerance` because a
    **joined** path's junction points can differ by a float ULP
    (`2.9289321881345245` against `2.928932188134524`) — an artifact of
    gdsfactory10's own rotation arithmetic, not a vertex gdsfactory9 has — which
    reads as a spurious 180-degree turn. The tolerance is six orders below the
    database grid, so no real step is dropped.
    """
    out = list(points[:1])
    if not out:
        return out
    last_x, last_y = out[0]
    append = out.append
    for point in points[1:]:
        x, y = point
        if abs(x - last_x) > tolerance or abs(y - last_y) > tolerance:
            append(point)
            last_x, last_y = x, y
    return out


def _as_cross_section(value: gt.CrossSectionSpec) -> gf.CrossSection:
    """A `CrossSectionSpec`: a name, a factory, a profile, gdsfactory9's dict
    spec, or the boundary-form reference dict."""
    from gdsfactory.pdk import get_cross_section

    return get_cross_section(_rehydrate(value))


def add_guide_port(component: gf.Component, name: str, port: gf.Port) -> None:
    """Pass on the port of a placed guide with the side its profile lies on.

    A symmetric profile has no side, so its port stays unmirrored."""
    component.add_port(name, port=port, keep_mirror=port.cross_section.is_asymmetric())


def band_aperture(layer: tuple[int, int], low: float, high: float) -> gf.CrossSection:
    """Rebase measured edges as a port rectangle, as native extra_ports does."""
    dbu = gf.kcl.dbu
    span = round((high - low) / dbu)
    half = span // 2
    return gf.CrossSection("rect", [(layer, -half * dbu, (span - half) * dbu)])


def _unwrap_headings(headings: list[float]) -> list[float]:
    """Unwrap consecutive headings so a turn through ±180 degrees stays continuous."""
    pi = math.pi
    two_pi = 2 * pi
    out = []
    append = out.append
    previous = None
    for heading in headings:
        if previous is not None:
            while heading - previous > pi:
                heading -= two_pi
            while heading - previous < -pi:
                heading += two_pi
        append(heading)
        previous = heading
    return out


def _offset_axes_array(
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The miter cos/sin and half-angle sin terms for an `(n, 2)` point array."""
    pi = math.pi
    raw = np.arctan2(points[1:, 1] - points[:-1, 1], points[1:, 0] - points[:-1, 0])
    steps = np.diff(raw)
    if steps.size and (steps.max() > pi or steps.min() < -pi):
        headings = np.asarray(_unwrap_headings(raw.tolist()))
    else:
        headings = raw
    if not headings.size:
        empty = np.empty(0)
        return empty, empty, empty
    padded = np.empty(headings.size + 2)
    padded[0] = headings[0]
    padded[1:-1] = headings
    padded[-1] = headings[-1]
    middle = (pi + padded[:-1] + padded[1:]) / 2
    return (
        np.cos(middle),
        np.sin(middle),
        np.sin((pi + padded[:-1] - padded[1:]) / 2),
    )


def sweep(
    component: gf.Component,
    points: Sequence[tuple[float, float]] | np.ndarray,
    cross_section: gf.cross_section.CrossSectionSpec,
    start_angle: float,
    end_angle: float,
    ports: tuple[str | None, str | None] | None = ("o1", "o2"),
    extra_ports: dict[int, tuple[str, str]] | None = None,
    simplify: dict[int, float] | None = None,
    port_type: str | None = None,
) -> None:
    """Draw `cross_section` along `points`, one or more simple polygons per
    band, and add a port at each end facing out of the path: delegates to the
    native Rust `extrude` with exact end angles.

    Each `extra_ports` entry `band: (start, end)` adds a port on that band,
    offset to its centre; each `simplify` entry `band: tolerance` simplifies
    that band's offset curves (`gdsfactory.simplify`), and a band it names no
    tolerance for takes the profile's own (`CrossSection.simplify`)."""
    cross_section = _as_cross_section(cross_section)
    pts = np.asarray(points, dtype=float)
    start = port_orientation(start_angle)
    end = port_orientation(end_angle)
    extrude_ports: tuple[str, str] | None = None
    port_types: dict[str, str] | None = None
    if ports is not None:
        first, last = ports
        if first is not None and last is not None:
            extrude_ports = (first, last)
            if port_type is not None:
                port_types = {first: port_type, last: port_type}

    ports_before = len(component.ports)
    if len(pts) >= 2:
        _extrude(
            component,
            cross_section,
            pts,
            ports=extrude_ports,
            extra_ports=extra_ports or None,
            simplify=simplify or None,
            angles=(start, end),
            port_types=port_types,
            keep_exact=True,
        )

    # A zero-length path (fewer than two distinct grid points, as a 2-point
    # 360-degree bend gives) draws no geometry in native `extrude`, so still
    # place any requested core ports directly. Partial `(name, None)` tuples
    # also land here.
    if (
        ports is not None
        and len(pts) >= 1
        and (extrude_ports is None or len(component.ports) == ports_before)
    ):
        first, last = ports
        if first is not None:
            component.add_port(
                first,
                float(pts[0, 0]),
                float(pts[0, 1]),
                port_orientation(start + 180),
                cross_section,
                mirror=cross_section.is_asymmetric(),
                port_type=port_type,
            )
        if last is not None:
            component.add_port(
                last,
                float(pts[-1, 0]),
                float(pts[-1, 1]),
                end,
                cross_section,
                port_type=port_type,
            )


def sweep_varying(
    component: gf.Component,
    points: Sequence[tuple[float, float]] | np.ndarray,
    widths: Sequence[float],
    cross_section: gf.cross_section.CrossSectionSpec,
    start_angle: float,
    end_angle: float,
    ports: tuple[str | None, str | None] | None = ("o1", "o2"),
) -> None:
    """Draw a straight of a per-point `widths` along `points` (gdsfactory9's
    `Path.extrude(width_function=...)`): the core band's edges are offset from
    its centre by half the width at each point, and each other band at its
    fixed `(layer, low, high)` offset."""
    cross_section = _as_cross_section(cross_section)
    pts = np.asarray(points, dtype=float)
    layer, low, high = cross_section.core
    centre = (low + high) / 2
    widths = [_snap_width(width) for width in widths]
    primary = cross_section.core_bands[0]
    start = port_orientation(start_angle)
    end = port_orientation(end_angle)
    if len(pts) >= 2:
        near = [centre - width / 2 for width in widths]
        far = [centre + width / 2 for width in widths]
        _extrude(
            component,
            cross_section,
            pts,
            ports=None,
            angles=(start, end),
            band_offsets={primary: (near, far)},
            keep_exact=True,
        )
    if ports is not None and len(pts) >= 1:
        first, last = ports
        if first is not None:
            component.add_port(
                first,
                float(pts[0, 0]),
                float(pts[0, 1]),
                port_orientation(start + 180),
                gf.rect(layer, widths[0]),
            )
        if last is not None:
            component.add_port(
                last,
                float(pts[-1, 0]),
                float(pts[-1, 1]),
                end,
                gf.rect(layer, widths[-1]),
            )


def _transition(kind: str, a: float, b: float, t: Sequence[float]) -> list[float]:
    """gdsfactory9's width and offset transitions from `a` to `b` at `t`."""
    if kind == "linear":
        return [a + ti * (b - a) for ti in t]
    if kind == "parabolic":
        return [a + math.sqrt(ti) * (b - a) for ti in t]
    if kind == "sine":
        return [a + (1 - math.cos(math.pi * ti)) * (b - a) / 2 for ti in t]
    raise ValueError(f"unknown transition {kind!r}")


def transition_sweep(
    component: gf.Component,
    points: Sequence[tuple[float, float]] | np.ndarray,
    cross_section1: gf.cross_section.CrossSectionSpec,
    cross_section2: gf.cross_section.CrossSectionSpec,
    width_type: str,
    offset_type: str,
    start_angle: float,
    end_angle: float,
    ports: tuple[str | None, str | None] | None = ("o1", "o2"),
) -> None:
    """Draw the transition from `cross_section1` to `cross_section2` along
    `points` (`gf.path.extrude_transition`): each band's width and centre
    move from the first profile's to the second's by `width_type` and
    `offset_type` (`linear`, `sine` or `parabolic`) over the path's length.
    The cores pair up, then the other bands layer by layer in order; a pair
    on two layers is not drawn. Ports at the ends sit on the core, on each
    end's profile; a name of None leaves that end's out."""
    cross_section1 = _as_cross_section(cross_section1)
    cross_section2 = _as_cross_section(cross_section2)
    bands1, bands2 = cross_section1.bands(), cross_section2.bands()
    from gdsfactory.cross_section.utils import _transition_pairs

    pairs = _transition_pairs(
        bands1, bands2, cross_section1.core_bands, cross_section2.core_bands
    )
    pts = np.asarray(points, dtype=float)
    lengths = [0.0]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.hypot(x1 - x0, y1 - y0))
    if lengths[-1] > 1e-3:
        t = [length / lengths[-1] for length in lengths]
        trans_bands: list[tuple[tuple[int, int], float, float]] = []
        band_offsets: dict[int, tuple[Sequence[float], Sequence[float]]] = {}
        for i, j in pairs:
            (layer1, low1, high1), (layer2, low2, high2) = bands1[i], bands2[j]
            if layer1 != layer2:
                continue
            offsets = _transition(
                offset_type, (low1 + high1) / 2, (low2 + high2) / 2, t
            )
            widths = _transition(width_type, high1 - low1, high2 - low2, t)
            lower = [o - w / 2 for o, w in zip(offsets, widths)]
            upper = [o + w / 2 for o, w in zip(offsets, widths)]
            band_index = len(trans_bands)
            trans_bands.append((layer1, min(low1, low2), max(high1, high2)))
            band_offsets[band_index] = (lower, upper)
        if trans_bands:
            profile = gf.CrossSection(
                "transition", trans_bands, domain=cross_section1.domain
            )
            _extrude(
                component,
                profile,
                pts,
                ports=None,
                angles=(port_orientation(start_angle), port_orientation(end_angle)),
                band_offsets=band_offsets,
                keep_exact=True,
            )
    first, last = ports or (None, None)
    if first:
        component.add_port(
            first,
            float(pts[0, 0]),
            float(pts[0, 1]),
            (start_angle + 180) % 360,
            cross_section1,
            mirror=cross_section1.is_asymmetric(),
        )
    if last:
        component.add_port(
            last, float(pts[-1, 0]), float(pts[-1, 1]), end_angle % 360, cross_section2
        )


def clockwise[*Extra](
    ports: list[tuple[float, float, float, *Extra]],
) -> list[tuple[float, float, float, *Extra]]:
    """`ports` — `(x, y, angle, ...)` tuples — in gdsfactory9's
    `auto_rename_ports` order: west ports south to north, then north west to
    east, east north to south, and south east to west. A port's side is its
    angle's quadrant, rounded down as kfactory does: 145 degrees faces north,
    215 west."""

    def side(port: tuple[float, float, float, *Extra]) -> str:
        return "ENWS"[int((port[2] % 360 + 1e-9) // 90) % 4]

    order = {
        "W": lambda port: port[1],
        "N": lambda port: port[0],
        "E": lambda port: -port[1],
        "S": lambda port: -port[0],
    }
    result = []
    for direction in "WNES":
        result += sorted(
            (p for p in ports if side(p) == direction), key=order[direction]
        )
    return result


def add_clockwise(
    component: gf.Component, ports: list[gf.Port], prefix: str = "o"
) -> None:
    """Adds copies of `ports` named `o1`, `o2`, ... in gdsfactory9's
    `auto_rename_ports` order (`clockwise`)."""
    for index, (*_, port) in enumerate(
        clockwise([(p.x, p.y, p.angle, p) for p in ports])
    ):
        component.add_port(f"{prefix}{index + 1}", port=port)


def rename_clockwise_key(port: gf.Port) -> tuple[int, float, float]:
    """kfactory's `rename_clockwise` sort key for a port."""
    internal = int(round(port.orientation / 90.0)) % 4
    a = {2: 0, 1: 1, 0: 2}.get(internal, 3)
    dir_1 = 1 if a < 2 else -1
    dir_2 = -1 if internal < 2 else 1
    key_1 = dir_1 * (port.x if a % 2 else port.y)
    key_2 = dir_2 * (port.y if a % 2 else port.x)
    return a, key_1, key_2


def add_numbered_ports(
    component: gf.Component, ports: list[gf.Port], prefix: str = "o", start: int = 1
) -> None:
    """Promote in construction order, assigning clockwise names in place.

    Keep the instance ports as the sources: clearing and re-adding anonymous
    ports after sorting would discard their circuit links.
    """
    order = sorted(range(len(ports)), key=lambda i: rename_clockwise_key(ports[i]))
    names = {i: f"{prefix}{rank}" for rank, i in enumerate(order, start)}
    for i, port in enumerate(ports):
        component.add_port(names[i], port=port)


def auto_rename_ports(
    component: gf.Component, optical: Sequence[str], electrical: Sequence[str]
) -> dict[str, str]:
    """Renames `component`'s ports as gdsfactory9's `auto_rename_ports`
    (`rename_clockwise_multi`): the `optical` ports become `o1`..., the
    `electrical` ones `e1`..., each in `rename_clockwise` order, keeping the
    port list's order. Returns the `{old name: new name}` map, so a caller can
    create a pin named for the old port that points at the renamed one, as
    gdsfactory9's pins keep their pre-rename names."""
    ports = list(component.ports)
    renamed = {}
    for names, prefix in ((optical, "o"), (electrical, "e")):
        subset = [
            (index, port) for index, port in enumerate(ports) if port.name in names
        ]
        for order, (index, _) in enumerate(
            sorted(subset, key=lambda item: rename_clockwise_key(item[1])), start=1
        ):
            renamed[index] = f"{prefix}{order}"
    component.clear_ports()
    by_name = {}
    for index, port in enumerate(ports):
        name = renamed.get(index, port.name)
        by_name[port.name] = name
        component.add_port(name, port=port)
    return by_name


def _dbu(um: float) -> int:
    """`um` microns in dbu (1 nm), snapped as the core does: to the nearest
    unit, ties away from zero (Python's `round` would take ties to even)."""
    value = abs(um) * 1000
    whole = math.floor(value)
    snapped = whole + 1 if value - whole >= 0.5 else whole
    return snapped if um >= 0 else -snapped


def _coincide(p: gf.Port, q: gf.Port) -> bool:
    """Whether ports `p` and `q` sit on the same point, compared in dbu (1 nm).

    A closing `connect` replaces the reference's transform, so a cell that
    closes a loop to record the net guards it with this: when the ends do not
    meet the net stays unrecorded and no geometry moves."""
    return _dbu(p.x) == _dbu(q.x) and _dbu(p.y) == _dbu(q.y)


def electrical_port(
    component: gf.Component,
    name: str,
    x: float,
    y: float,
    angle: float,
    width: float,
    layer: "gt.LayerSpec",
    port_type: str = "electrical",
    link: gf.Port | None = None,
) -> None:
    """An electrical port: a `width`-wide built-in profile on `layer`.

    The band is built from the width's half-extents, as a named cross-section
    of the same width is (`tapers._helpers.profile`), so an odd-dbu width lands
    on the 2x grid the way gdsfactory9's `add_port(width=...)` snaps one and a
    join to a snapped cross-section band is accepted.

    `link` is an optional port of a child reference: the new port is then
    linked to it (the recorded netlist lists the port), while `x`, `y`,
    `angle` and the profile stay as given. The link is made only when the
    child's port sits on the same dbu point: a child on the 2x grid (an
    odd-dbu extent) can be 1 dbu off, and a link between two ports that do
    not meet would be reported as a stale net, so the port is left unlinked."""
    if link is not None and not (_dbu(link.x) == _dbu(x) and _dbu(link.y) == _dbu(y)):
        link = None
    profile = gf.CrossSection("rect", [(layer, -width / 2, width / 2)])
    component.add_port(name, x, y, angle % 360, profile, port_type=port_type, port=link)


def _parse_component_name(name: str) -> tuple[str, bool]:
    """gdsfactory9's `parse_component_name`: a leading `!` on a multi-character
    symbol means the placed reference is flipped about its input port."""
    return (name[1:], True) if len(name) != 1 and name[0] == "!" else (name, False)


def _flip_ref(ref: gf.Instance, port_name: str) -> gf.Instance:
    """gdsfactory9's `_flip_ref`: mirror the reference about its `port_name`
    port, across the horizontal line at its `y` when the port faces 0 or 180,
    else across the vertical line at its `x`."""
    port = ref.ports[port_name]
    if port.angle % 180 == 0:
        ref.mirror_y(port.y)
    else:
        ref.mirror_x(port.x)
    return ref


def sequence(
    c: gf.Component,
    sequence: str,
    symbols: dict[str, tuple[gf.Component, str, str]],
    start_orientation: float = 0.0,
    add_ports: bool = True,
) -> gf.Component:
    """Places `sequence` in `c` as gdsfactory9's `component_sequence` does:
    each symbol's component connected by its in port to the previous one's
    out port, the first turned `start_orientation`. A `!` before a symbol
    flips that reference about its in port. Each placement is named
    `<symbol><n>` (`A1`, `A2`, …), so `c.insts[name]` reads it back. `o1` is
    the first in port, `o2` the last out port; with `add_ports` False neither
    is added, for a cell that names its own ports."""
    named = Counter()

    symbol = sequence[0] if "!" not in sequence[0] else sequence[:2]
    index = 2 if "!" in sequence[0] else 1
    name, do_flip = _parse_component_name(symbol)
    component, port_in, prev_out = symbols[name]
    previous = c.add_ref(component, name=f"{symbol}{index}")
    named.update({name: 1})
    if do_flip:
        previous = _flip_ref(previous, port_in)
    previous.rotate(start_orientation)
    if add_ports:
        c.add_port("o1", port=previous[port_in])

    ref = previous
    next_out = prev_out
    while index < len(sequence):
        s = sequence[index]
        if s == "!":
            if index + 1 >= len(sequence):
                index += 1
                continue
            s = sequence[index + 1]
            do_flip = True
            index += 1
        else:
            do_flip = False
        index += 1
        component, port_in, next_out = symbols[s]
        named.update({s: 1})
        ref = c.add_ref(component, name=f"{s}{named[s]}")
        if do_flip:
            ref = _flip_ref(ref, port_in)
        ref.connect(port_in, previous[prev_out])
        previous = ref
        prev_out = next_out

    if add_ports:
        c.add_port("o2", port=ref[next_out])
    return c


def topic(
    radius: float = 10.0, angle: float = 90.0, p: float = 0.1, npoints: int = 100
) -> tuple[list[tuple[float, float]], float]:
    """A Third Order Polynomial Interconnected Circular (TOPIC) bend from the
    origin heading +x, turning `angle` degrees: `gf.path.topic`, point for
    point. Returns the points and the bend's minimum radius of
    curvature `Rc`."""
    if p < 0.0 or p >= 0.5:
        raise ValueError("p must be between 0 and 0.5")
    if abs(angle) <= 1e-6:
        raise ValueError("the bend's total angle must be larger than 1e-6")
    if p < 1e-4:
        return arc(radius, angle, npoints), radius

    theta_t = math.radians(abs(angle))
    theta_p = p * theta_t

    def theta_of_s(s: float | np.ndarray, Rc: float) -> np.ndarray:
        """Accumulated angle along the TOP section."""
        return (4 * Rc * theta_p * np.asarray(s) ** 3 - np.asarray(s) ** 4) / (
            16 * Rc**4 * theta_p**3
        )

    def x0_y0(Rc: float) -> tuple[float, float]:
        """Numerically integrate the Fresnel-like integrals for `Rc`."""
        s_max = 2 * Rc * theta_p
        x0_int = _numerics.quad(lambda s: np.cos(theta_of_s(s, Rc)), 0, s_max)
        y0_int = _numerics.quad(lambda s: np.sin(theta_of_s(s, Rc)), 0, s_max)
        return x0_int - Rc * math.sin(theta_p), y0_int + Rc * math.cos(theta_p)

    def constraint(Rc: float) -> float:
        if Rc <= 0:
            return 1e9
        x0, y0 = x0_y0(Rc)
        return x0 * math.cos(theta_t / 2) + (y0 - radius) * math.sin(theta_t / 2)

    try:
        Rc = _numerics.brentq(constraint, 1e-3 * radius, radius, xtol=1e-9, maxiter=500)
    except ValueError:
        scanned = np.linspace(1e-3 * radius, radius, 1000)
        residuals = [constraint(value) for value in scanned]
        sign_changes = np.where(np.diff(np.sign(residuals)))[0]
        if len(sign_changes) == 0:
            raise RuntimeError("no root found for the TOPIC constraint")
        Rc = _numerics.brentq(
            constraint, scanned[sign_changes[0]], scanned[sign_changes[0] + 1]
        )

    x0, y0 = x0_y0(Rc)

    n_points_circ = int(npoints * (Rc * (theta_t - 2 * theta_p)) / (radius * theta_t))
    n_points_top = max(2, (npoints - n_points_circ) // 2)
    if 2 * n_points_top + n_points_circ == npoints - 1:
        n_points_circ += 1

    l_vals = np.linspace(0, 2 * Rc * theta_p, n_points_top)
    theta_vals = theta_of_s(l_vals, Rc)
    x_top = _numerics.cumulative_trapezoid(np.cos(theta_vals), l_vals)
    y_top = _numerics.cumulative_trapezoid(np.sin(theta_vals), l_vals)

    theta_list = np.linspace(theta_p, theta_t - theta_p, n_points_circ + 2)
    x_arc = np.array([x0 + Rc * math.sin(t) for t in theta_list[1:-1]])
    y_arc = np.array([y0 - Rc * math.cos(t) for t in theta_list[1:-1]])

    dist = np.sqrt(x_top**2 + (radius - y_top) ** 2)
    thetas = np.arcsin(np.clip(x_top / dist, -1, 1))
    x_top_prime = (dist * np.sin(theta_t - thetas))[::-1]
    y_top_prime = (radius - dist * np.cos(theta_t - thetas))[::-1]

    # A negative angle mirrors the bend about the x axis, as in euler.
    sign = -1 if angle < 0 else 1
    points = list(
        zip(
            np.concatenate([x_top, x_arc, x_top_prime]).tolist(),
            (sign * np.concatenate([y_top, y_arc, y_top_prime])).tolist(),
        )
    )
    return points, Rc


def transition_adiabatic(
    w1: float,
    w2: float,
    neff_w: Callable[..., float | np.ndarray],
    wavelength: float = 1.55,
    alpha: float = 1.0,
    max_length: float = 200,
    num_points_ODE: int = 2000,
    substeps: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """The optimal adiabatic transition from `w1` to `w2`: `gf.path.
    transition_adiabatic`, whose first-order ODE `dW/dx = alpha ·
    wavelength / (neff(W) · W)` scipy integrates with `odeint`. It is
    separable, so the curve is `x(W) = ∫ neff(t) · t / (alpha · wavelength)
    dt`. Integrate on a fine width grid, then sample the entire curve on
    a uniform x grid. The last integral sample is the required length."""
    if num_points_ODE < 2:
        raise ValueError("num_points_ODE must be at least 2")
    if alpha <= 0 or wavelength <= 0:
        raise ValueError("alpha and wavelength must be positive")
    if w1 == w2:
        return np.array([0.0]), np.array([w1], dtype=float)

    wmin, wmax = sorted((w1, w2))
    widths = np.linspace(wmin, wmax, num_points_ODE * substeps + 1)
    integrand = neff_w(widths) * widths / (alpha * wavelength)
    positions = np.concatenate(
        [[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(widths))]
    )
    length = float(positions[-1])
    if not np.all(np.isfinite(positions)) or np.any(np.diff(positions) <= 0):
        raise ValueError("the adiabatic transition requires increasing positions")
    if length > max_length and not math.isclose(length, max_length):
        raise ValueError(
            f"Adiabatic transition needs {length:.6g} um, exceeding {max_length=} um"
        )
    x = np.linspace(0, length, num_points_ODE)
    solution = np.interp(x, positions, widths)
    return x, solution[::-1] if w2 < w1 else solution
