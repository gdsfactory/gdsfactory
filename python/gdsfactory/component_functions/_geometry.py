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
from collections.abc import Callable, Sequence
from functools import lru_cache
from itertools import pairwise, repeat

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory._gdsf import _snap_width
from gdsfactory._resolve import _rehydrate
from gdsfactory.component_functions import _numerics

# gdsfactory's generic PDK: one bend point per 20 nm of arc, and never more
# than 5 degrees between two points.
BEND_POINTS_DISTANCE = 0.02
MAX_DEGREES_PER_BEND_POINT = 5.0
# Below this many points, numpy's call overhead outweighs the loop.
_VECTORIZE_MIN_POINTS = 24
_EULER_MIN_POINTS = 48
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
    t = np.linspace(math.radians(-90), math.radians(angle - 90), npoints)
    return list(zip((r * np.cos(t)).tolist(), (r * (np.sin(t) + 1)).tolist()))


def straight_points(length: float, npoints: int = 2) -> list[tuple[float, float]]:
    """`gf.path.straight`: `npoints` along +x over `length`."""
    return [(x, 0.0) for x in linspace(0, length, npoints)]


def path_length(points: Sequence[tuple[float, float]] | np.ndarray) -> float:
    """The length along `points`: the sum of its segment lengths."""
    hypot = math.hypot
    if isinstance(points, np.ndarray):
        if len(points) < 2:
            return 0.0
        steps = np.diff(points, axis=0)
        if len(steps) < _VECTORIZE_MIN_POINTS:
            return sum(map(hypot, steps[:, 0].tolist(), steps[:, 1].tolist()))
        return float(np.hypot(steps[:, 0], steps[:, 1]).sum())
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


def _fresnel_array(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`_fresnel` for every parameter in `t` at once."""
    t2 = t * t
    t4 = t2 * t2
    power = t.copy()
    factorial = 1.0
    cos_sum = np.zeros_like(t)
    sin_sum = np.zeros_like(t)
    if not t.size:
        return cos_sum, sin_sum
    for n in range(40):
        if n > 0:
            power = power * t4
            factorial *= (2 * n - 1) * (2 * n)
        cos_term = power / ((4 * n + 1) * factorial)
        sin_term = power * t2 / ((4 * n + 3) * factorial * (2 * n + 1))
        sign = -1.0 if n % 2 else 1.0
        cos_sum += sign * cos_term
        sin_sum += sign * sin_term
        # Terms decay quickly for the bend angles; once the largest is below
        # double precision every element is converged to the same tolerance.
        if np.abs(cos_term).max() < 1e-18 and np.abs(sin_term).max() < 1e-18:
            break
    return cos_sum, sin_sum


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
    npoints = max(int(npoints), 2) if npoints else bend_npoints(angle, radius)
    # numpy rounds half to even, and so does round().
    num_euler = int(round(2 * p / (p + 1) * npoints))
    num_arc = npoints - num_euler
    if npoints <= 2:
        num_euler, num_arc = 0, 2

    vectorized = npoints >= _EULER_MIN_POINTS
    xs, ys = [], []
    dx = dy = 0.0
    if num_euler > 0:
        if vectorized:
            t = np.linspace(0, sp / math.sqrt(2), num_euler)
            c, s = _fresnel_array(t)
            sqrt2 = math.sqrt(2)
            xs = (sqrt2 * c).tolist()
            ys = (sqrt2 * s).tolist()
        else:
            for t in linspace(0, sp / math.sqrt(2), num_euler):
                c, s = _fresnel(t)
                xs.append(math.sqrt(2) * c)
                ys.append(math.sqrt(2) * s)
        quarter = p * alpha / 4
        sinc_quarter = math.sin(quarter) / quarter
        dx = xs[-1] - sp / 2 * sinc_quarter * math.cos(quarter)
        dy = ys[-1] - sp**3 / 8 * sinc_quarter**2
    arc_x, arc_y = [], []
    if num_arc > 0 and vectorized:
        a = np.linspace(p * alpha / 2, alpha / 2, num_arc)
        arc_x = (rp * np.sin(a) + dx).tolist()
        arc_y = (rp * (1 - np.cos(a)) + dy).tolist()
    else:
        for a in linspace(p * alpha / 2, alpha / 2, num_arc):
            arc_x.append(rp * math.sin(a) + dx)
            arc_y.append(rp * (1 - math.cos(a)) + dy)
    xs += arc_x[1:]
    ys += arc_y[1:]

    # The second half is the first, mirrored and turned to continue it.
    first_x = np.asarray(xs)
    first_y = np.asarray(ys)
    second_x = first_x[::-1].copy()
    second_y = -first_y[::-1]
    if angle != 180.0:
        radians = math.radians(angle - 180)
        cos, sin = math.cos(radians), math.sin(radians)
        rotated_x = second_x * cos - second_y * sin
        rotated_y = second_x * sin + second_y * cos
        second_x, second_y = rotated_x, rotated_y
    shift_x = first_x[-1] - second_x[0]
    shift_y = first_y[-1] - second_y[0]
    second_x += shift_x
    second_y += shift_y
    # Drop the duplicated junction point, but keep it when the first half is a
    # single point (gdsfactory's `points1[:-1 if len(points1) > 1 else None]`):
    # a 2-point bend is a straight line, and dropping its only point left a
    # 1-point path that `sweep` cannot draw.
    if len(first_x) > 1:
        point_x = np.concatenate((first_x[:-1], second_x))
        point_y = np.concatenate((first_y[:-1], second_y))
    else:
        point_x = np.concatenate((first_x, second_x))
        point_y = np.concatenate((first_y, second_y))

    end_x, end_y = float(point_x[-1]), float(point_y[-1])
    if abs(180 - angle) < 1e-3:
        reff = end_y / 2
    else:
        reff = end_y - math.tan(math.radians(angle - 90)) * end_x
    scale = radius / reff if use_eff else radius / rp
    point_x *= scale
    point_y *= scale
    if mirror:
        point_y = -point_y
    return list(zip(point_x.tolist(), point_y.tolist()))


@lru_cache(maxsize=16)
def _bezier_weights(n: int, npoints: int) -> tuple[tuple[float, ...], ...]:
    """Bernstein weights for each parameter of an `n`-degree curve; the bend
    optimizer evaluates the same `(n, npoints)` many times."""
    return tuple(
        tuple(math.comb(n, k) * (1 - t) ** (n - k) * t**k for k in range(n + 1))
        for t in linspace(0, 1, npoints)
    )


@lru_cache(maxsize=16)
def _bezier_weights_array(n: int, npoints: int) -> np.ndarray:
    return np.asarray(_bezier_weights(n, npoints), dtype=float)


def _bezier_array(
    control_points: Sequence[tuple[float, float]], npoints: int
) -> np.ndarray:
    """`npoints` points along the Bezier curve of `control_points`, as an array."""
    weights = _bezier_weights_array(len(control_points) - 1, npoints)
    points = np.zeros((npoints, 2), dtype=float)
    for weight, (px, py) in zip(weights.T, control_points):
        points[:, 0] += weight * px
        points[:, 1] += weight * py
    return points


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


def _offset(
    points: Sequence[tuple[float, float]] | np.ndarray,
    cos_mid: Sequence[float],
    sin_mid: Sequence[float],
    sin_half: Sequence[float],
    offset: float | list[float],
    start_angle: float,
    end_angle: float,
) -> list[tuple[float, float]]:
    """`points` offset by `offset` (one value, or one per point) to the right
    of the path, mitered at each vertex, with the two ends offset square to
    `start_angle` / `end_angle` (gdsfactory9's `centerpoint_offset_curve`)."""
    curve = []
    append = curve.append
    if isinstance(offset, list):
        offsets = offset
        first, last = offset[0], offset[-1]
    else:
        offsets = repeat(offset)
        first = last = offset
    # A 180-degree turn has no finite miter (`sin_half` is zero): leave the
    # vertex unoffset rather than dividing by zero, as numpy would give an
    # infinity upstream.
    for (x, y), c, s, h, o in zip(points, cos_mid, sin_mid, sin_half, offsets):
        distance = o / h if h else 0.0
        append((x - distance * c, y - distance * s))
    for index, angle, value in ((0, start_angle, first), (-1, end_angle, last)):
        radians = math.radians(angle)
        x, y = points[index]
        curve[index] = (
            x + math.sin(radians) * value,
            y - math.cos(radians) * value,
        )
    return curve


def _offset_array(
    points: np.ndarray,
    cos_mid: np.ndarray,
    sin_mid: np.ndarray,
    sin_half: np.ndarray,
    offset: float,
    start_angle: float,
    end_angle: float,
) -> np.ndarray:
    """`_offset` for a scalar `offset`, on an `(n, 2)` point array."""
    distance = np.zeros_like(sin_half)
    # A 180-degree turn has no finite miter (`sin_half` is zero): leave the
    # vertex unoffset rather than dividing by zero, as numpy would give an
    # infinity upstream.
    np.divide(offset, sin_half, out=distance, where=sin_half != 0)
    result = np.empty_like(points, dtype=float)
    result[:, 0] = points[:, 0] - distance * cos_mid
    result[:, 1] = points[:, 1] - distance * sin_mid
    for index, angle in ((0, start_angle), (-1, end_angle)):
        radians = math.radians(angle)
        result[index, 0] = points[index, 0] + math.sin(radians) * offset
        result[index, 1] = points[index, 1] - math.cos(radians) * offset
    return result


def _offset_polygon_array(
    points: np.ndarray,
    cos_mid: np.ndarray,
    sin_mid: np.ndarray,
    sin_half: np.ndarray,
    low: float,
    high: float,
    start_angle: float,
    end_angle: float,
) -> np.ndarray:
    """One band's closed polygon along an `(n, 2)` point array."""
    count = len(points)
    inverse = np.zeros_like(sin_half)
    np.divide(1.0, sin_half, out=inverse, where=sin_half != 0)
    offset_x = inverse * cos_mid
    offset_y = inverse * sin_mid
    x = points[:, 0]
    y = points[:, 1]
    polygon = np.empty((2 * count, 2), dtype=float)
    polygon[:count, 0] = x - high * offset_x
    polygon[:count, 1] = y - high * offset_y
    polygon[count:, 0] = (x - low * offset_x)[::-1]
    polygon[count:, 1] = (y - low * offset_y)[::-1]
    start = math.radians(start_angle)
    end = math.radians(end_angle)
    start_sin, start_cos = math.sin(start), math.cos(start)
    end_sin, end_cos = math.sin(end), math.cos(end)
    first_x, first_y = points[0]
    last_x, last_y = points[-1]
    polygon[0, 0] = first_x + start_sin * high
    polygon[0, 1] = first_y - start_cos * high
    polygon[count - 1, 0] = last_x + end_sin * high
    polygon[count - 1, 1] = last_y - end_cos * high
    polygon[count, 0] = last_x + end_sin * low
    polygon[count, 1] = last_y - end_cos * low
    polygon[2 * count - 1, 0] = first_x + start_sin * low
    polygon[2 * count - 1, 1] = first_y - start_cos * low
    return polygon


def _shoelace(polygon: np.ndarray) -> float:
    """Twice the signed area of `polygon` (the shoelace sum), for a zero-area
    test: an empty band must not be stored as a degenerate polygon."""
    x = polygon[:, 0]
    y = polygon[:, 1]
    return float(
        np.dot(x[:-1], y[1:]) + x[-1] * y[0] - np.dot(y[:-1], x[1:]) - y[-1] * x[0]
    )


def _distinct(
    points: Sequence[tuple[float, float]] | np.ndarray,
    tolerance: float = _DISTINCT_TOLERANCE,
) -> list[tuple[float, float]]:
    """`points` without a repeated consecutive point.

    A zero-length step has no heading (`atan2(0, 0)`), and its `sin_half` is
    zero, so `_offset` divides by it; gdsfactory9's paths never carry one, and a
    path of fewer than two distinct points draws nothing. The comparison is by
    `tolerance` because a **joined** path's junction points can differ by a
    float ULP (`2.9289321881345245` against `2.928932188134524`) — an artifact
    of gdsfactory10's own rotation arithmetic, not a vertex gdsfactory9 has — which reads
    as a spurious 180-degree turn. The tolerance is six orders below the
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


def _distinct_or_points(
    points: np.ndarray, tolerance: float = _DISTINCT_TOLERANCE
) -> np.ndarray | None:
    """`points` when every consecutive step is outside the `_distinct` tolerance."""
    steps = np.abs(np.diff(points, axis=0))
    if ((steps[:, 0] > tolerance) | (steps[:, 1] > tolerance)).all():
        return points
    return None


def _as_cross_section(value: gt.CrossSectionSpec) -> gf.CrossSection:
    """A `CrossSectionSpec`: a name, a factory, a profile, gdsfactory9's dict
    spec, or the boundary-form reference dict."""
    if isinstance(value, gf.CrossSection):
        return value
    from gdsfactory.pdk import get_cross_section

    return get_cross_section(_rehydrate(value))


def band_aperture(layer: tuple[int, int], low: float, high: float) -> gf.CrossSection:
    """Rebase measured edges as a port rectangle, as native extra_ports does."""
    dbu = gf.kcl.dbu
    span = round((high - low) / dbu)
    half = span // 2
    return gf.CrossSection("rect", [(layer, -half * dbu, (span - half) * dbu)])


def _offset_axes(
    points: Sequence[tuple[float, float]] | np.ndarray,
) -> tuple[list[float], list[float], list[float]]:
    """The miter cos/sin and half-angle sin terms `_offset` uses along `points`."""
    pi = math.pi
    two_pi = 2 * pi
    atan2 = math.atan2
    headings = []
    append = headings.append
    previous = None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        heading = atan2(y1 - y0, x1 - x0)
        if previous is not None:
            while heading - previous > pi:
                heading -= two_pi
            while heading - previous < -pi:
                heading += two_pi
        append(heading)
        previous = heading
    if not headings:
        return [], [], []
    padded = [headings[0], *headings, headings[-1]]
    if len(padded) < _VECTORIZE_MIN_POINTS:
        cos, sin = math.cos, math.sin
        cos_mid, sin_mid, sin_half = [], [], []
        append_cos, append_sin, append_half = (
            cos_mid.append,
            sin_mid.append,
            sin_half.append,
        )
        for before, after in zip(padded, padded[1:]):
            middle = (pi + before + after) / 2
            append_cos(cos(middle))
            append_sin(sin(middle))
            append_half(sin((pi + before - after) / 2))
        return cos_mid, sin_mid, sin_half
    angles = np.asarray(padded)
    middle = (pi + angles[:-1] + angles[1:]) / 2
    return (
        np.cos(middle).tolist(),
        np.sin(middle).tolist(),
        np.sin((pi + angles[:-1] - angles[1:]) / 2).tolist(),
    )


def _offset_axes_array(
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`_offset_axes` for an `(n, 2)` point array, returning arrays."""
    count = len(points)
    if count < 2:
        empty = np.empty(0)
        return empty, empty, empty
    dx = points[1:, 0] - points[:-1, 0]
    dy = points[1:, 1] - points[:-1, 1]
    lengths = np.hypot(dx, dy)
    if not (lengths > 0).all():
        cos_mid, sin_mid, sin_half = _offset_axes(points)
        return np.asarray(cos_mid), np.asarray(sin_mid), np.asarray(sin_half)
    ux = dx / lengths
    uy = dy / lengths
    padded_x = np.empty(count + 1)
    padded_y = np.empty(count + 1)
    padded_x[0] = ux[0]
    padded_x[1:count] = ux
    padded_x[count] = ux[-1]
    padded_y[0] = uy[0]
    padded_y[1:count] = uy
    padded_y[count] = uy[-1]
    before_x = padded_x[:-1]
    before_y = padded_y[:-1]
    after_x = padded_x[1:]
    after_y = padded_y[1:]
    # The miter bisector points along the sum of the adjacent unit headings;
    # sin_half is the cosine of half the turn, derived from their dot product.
    sum_x = before_x + after_x
    sum_y = before_y + after_y
    norm = np.hypot(sum_x, sum_y)
    bisector_x = np.zeros_like(sum_x)
    bisector_y = np.zeros_like(sum_y)
    np.divide(sum_x, norm, out=bisector_x, where=norm != 0)
    np.divide(sum_y, norm, out=bisector_y, where=norm != 0)
    dot = before_x * after_x + before_y * after_y
    return (
        -bisector_y,
        bisector_x,
        np.sqrt(np.maximum(0.0, (1.0 + dot) * 0.5)),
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
    """Draw `cross_section` along `points`, one polygon per band, and add a port
    at each end facing out of the path: `Path.extrude` for a curve.

    `gdsfactory.extrude` takes the end angles from the end segments, which on a
    sampled curve are off by half a step; this places them exactly at
    `start_angle` and `end_angle` (degrees, the direction of travel). Each
    `extra_ports` entry `band: (start, end)` adds a port on that band, offset to
    its centre; each `simplify` entry `band: tolerance` simplifies that band's
    offset curves (`gdsfactory.simplify`), and a band it names no tolerance for takes the profile's own
    (`CrossSection.simplify`)."""
    cross_section = _as_cross_section(cross_section)
    # A zero-length path (two coincident ends, as a 2-point bend gives) draws no
    # geometry — gdsfactory's extrude gives an empty component with its ports —
    # so the offsets work on the distinct points and the bands are skipped
    # outright when there are fewer than two of them.
    # The caller's tolerance for a band wins over the profile's own
    # (gdsfactory's `cladding_simplify`).
    tolerances = {**dict(cross_section.simplify), **(simplify or {})}
    bands = cross_section.bands()
    use_array = len(points) >= _VECTORIZE_MIN_POINTS and not any(
        tolerances.get(index) for index in range(len(bands))
    )
    if use_array:
        curve_xy = _distinct_or_points(np.asarray(points, dtype=float))
        if curve_xy is None:
            curve = _distinct(points)
            curve_xy = (
                np.asarray(curve, dtype=float)
                if len(curve) >= _VECTORIZE_MIN_POINTS
                else None
            )
        else:
            curve = None
    else:
        curve = _distinct(points)
        curve_xy = None
    curve_len = len(curve_xy) if curve_xy is not None else len(curve)
    if curve_len < 2:
        bands = []
    if curve_xy is not None:
        axes = _offset_axes_array(curve_xy)
    else:
        axes = _offset_axes(curve)
    cos_mid, sin_mid, sin_half = axes
    for index, (layer, low, high) in enumerate(bands):
        if high <= low:
            continue
        tolerance = tolerances.get(index)
        if curve_xy is not None:
            polygon = _offset_polygon_array(
                curve_xy,
                cos_mid,
                sin_mid,
                sin_half,
                low,
                high,
                start_angle,
                end_angle,
            )
        else:
            right = _offset(
                curve, cos_mid, sin_mid, sin_half, high, start_angle, end_angle
            )
            left = _offset(
                curve, cos_mid, sin_mid, sin_half, low, start_angle, end_angle
            )
            if tolerance:
                right = gf.simplify(right, tolerance)
                left = gf.simplify(left, tolerance)
            # `gdsfactory.simplify` returns an array, so concatenate rather than `+`
            # (numpy's `+` would add the two edges element-wise).
            polygon = np.concatenate([right, left[::-1]])
        # A path that collapsed to a line — a 2-point bend whose euler returns
        # duplicate points, so every heading is the same and the end offsets
        # square to the ends — draws a zero-area sliver here, while
        # gdsfactory's extrude draws **nothing** (the component keeps its
        # ports and an empty bbox). Skip the band rather than store it.
        if abs(_shoelace(polygon)) <= 1e-9:
            continue
        component.add_polygon(polygon, layer)
    if ports:
        first, last = ports
        # Without a `port_type` the ports carry the cross-section's domain.
        component.add_port(
            first,
            *points[0],
            port_orientation(start_angle + 180),
            cross_section,
            port_type=port_type,
        )
        component.add_port(
            last,
            *points[-1],
            port_orientation(end_angle),
            cross_section,
            port_type=port_type,
        )
    for index, (first, last) in ((extra_ports or {}) if curve_len >= 2 else {}).items():
        layer, low, high = bands[index]
        if curve_xy is not None:
            band = _offset_array(
                curve_xy,
                cos_mid,
                sin_mid,
                sin_half,
                (low + high) / 2,
                start_angle,
                end_angle,
            )
        else:
            band = _offset(
                curve,
                cos_mid,
                sin_mid,
                sin_half,
                (low + high) / 2,
                start_angle,
                end_angle,
            )
        start, finish = band[0], band[-1]
        profile = band_aperture(layer, low, high)
        component.add_port(first, *start, port_orientation(start_angle + 180), profile)
        component.add_port(last, *finish, port_orientation(end_angle), profile)


def sweep_chunks(
    component: gf.Component,
    points: Sequence[tuple[float, float]] | np.ndarray,
    cross_section: gf.cross_section.CrossSectionSpec,
    chunk: int,
    boundary_angle: Callable[[int], float],
) -> None:
    """`sweep` `points` in consecutive chunks of `chunk` points, each chunk
    capped square to `boundary_angle(index)` at its ends. The offset axes are
    computed once for the whole path; a path long enough to be split into
    several GDSII records otherwise repeats the trigonometry for every chunk."""
    cross_section = _as_cross_section(cross_section)
    tolerances = dict(cross_section.simplify)
    bands = cross_section.bands()

    def sweep_each_chunk() -> None:
        for start in range(0, len(points) - 1, chunk):
            piece = points[start : start + chunk + 1]
            if len(piece) < 2:
                continue
            sweep(
                component,
                piece,
                cross_section,
                boundary_angle(start),
                boundary_angle(start + len(piece) - 1),
                ports=None,
            )

    if any(tolerances.get(index) for index in range(len(bands))):
        sweep_each_chunk()
        return
    curve_xy = np.asarray(points, dtype=float)
    if len(curve_xy) < 2:
        return
    if _distinct_or_points(curve_xy) is None:
        sweep_each_chunk()
        return
    cos_mid, sin_mid, sin_half = _offset_axes_array(curve_xy)
    count = len(curve_xy)
    for start in range(0, count - 1, chunk):
        stop = min(start + chunk, count - 1)
        piece = curve_xy[start : stop + 1]
        c_mid = cos_mid[start : stop + 1]
        s_mid = sin_mid[start : stop + 1]
        s_half = sin_half[start : stop + 1]
        start_angle = boundary_angle(start)
        end_angle = boundary_angle(stop)
        for layer, low, high in bands:
            if high <= low:
                continue
            polygon = _offset_polygon_array(
                piece, c_mid, s_mid, s_half, low, high, start_angle, end_angle
            )
            if abs(_shoelace(polygon)) <= 1e-9:
                continue
            component.add_polygon(polygon, layer)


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
    cos_mid, sin_mid, sin_half = _offset_axes(points)
    layer, low, high = cross_section.core
    centre = (low + high) / 2
    widths = [_snap_width(width) for width in widths]
    right = _offset(
        points,
        cos_mid,
        sin_mid,
        sin_half,
        [centre + width / 2 for width in widths],
        start_angle,
        end_angle,
    )
    left = _offset(
        points,
        cos_mid,
        sin_mid,
        sin_half,
        [centre - width / 2 for width in widths],
        start_angle,
        end_angle,
    )
    component.add_polygon(right + left[::-1], layer)
    # Only the primary varies. Other cores, like auxiliary bands, stay fixed.
    primary = cross_section.core_bands[0]
    for index, (band_layer, band_low, band_high) in enumerate(cross_section.bands()):
        if index == primary:
            continue
        if band_high <= band_low:
            continue
        right = _offset(
            points, cos_mid, sin_mid, sin_half, band_high, start_angle, end_angle
        )
        left = _offset(
            points, cos_mid, sin_mid, sin_half, band_low, start_angle, end_angle
        )
        component.add_polygon(right + left[::-1], band_layer)
    if ports:
        first, last = ports
        component.add_port(
            first,
            *points[0],
            port_orientation(start_angle + 180),
            gf.rect(layer, widths[0]),
        )
        component.add_port(
            last, *points[-1], port_orientation(end_angle), gf.rect(layer, widths[-1])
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
    lengths = [0.0]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.hypot(x1 - x0, y1 - y0))
    t = [length / lengths[-1] for length in lengths]
    cos_mid, sin_mid, sin_half = _offset_axes(points)
    for i, j in pairs:
        (layer1, low1, high1), (layer2, low2, high2) = bands1[i], bands2[j]
        offsets = _transition(offset_type, (low1 + high1) / 2, (low2 + high2) / 2, t)
        widths = _transition(width_type, high1 - low1, high2 - low2, t)
        upper = _offset(
            points,
            cos_mid,
            sin_mid,
            sin_half,
            [o + w / 2 for o, w in zip(offsets, widths)],
            start_angle,
            end_angle,
        )
        lower = _offset(
            points,
            cos_mid,
            sin_mid,
            sin_half,
            [o - w / 2 for o, w in zip(offsets, widths)],
            start_angle,
            end_angle,
        )
        if layer1 == layer2 and lengths[-1] > 1e-3:
            component.add_polygon(upper + lower[::-1], layer1)
    first, last = ports or (None, None)
    if first:
        component.add_port(
            first,
            *points[0],
            (start_angle + 180) % 360,
            cross_section1,
            mirror=cross_section1.is_asymmetric(),
        )
    if last:
        component.add_port(last, *points[-1], end_angle % 360, cross_section2)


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
    a = (2, 1, 0, 3)[internal]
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
    entries = [(index, port, port.name) for index, port in enumerate(ports)]
    renamed = {}
    for names, prefix in ((optical, "o"), (electrical, "e")):
        subset = [
            (rename_clockwise_key(port), index)
            for index, port, name in entries
            if name in names
        ]
        for order, (_, index) in enumerate(sorted(subset), start=1):
            renamed[index] = f"{prefix}{order}"
    component.clear_ports()
    by_name = {}
    add_port = component.add_port
    for index, port, old_name in entries:
        name = renamed.get(index, old_name)
        by_name[old_name] = name
        add_port(name, port=port)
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
    named: dict[str, int] = {}

    symbol = sequence[0] if "!" not in sequence[0] else sequence[:2]
    index = 2 if "!" in sequence[0] else 1
    name, do_flip = _parse_component_name(symbol)
    component, port_in, prev_out = symbols[name]
    previous = c.add_ref(component, name=f"{symbol}{index}")
    named[name] = 1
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
        count = named.get(s, 0) + 1
        named[s] = count
        ref = c.add_ref(component, name=f"{s}{count}")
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
