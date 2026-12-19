"""bends.bend_modified_hermite: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions._profile import resolve_profile
from gdsfactory.component_functions.tapers._helpers import core, profile
from gdsfactory.cross_section.utils import validate_radius

__all__ = [
    "bend_modified_hermite",
    "bend_modified_hermite180",
    "bend_modified_hermite_all_angle",
    "bend_modified_hermite_s",
]


def _hermite(
    t: np.ndarray, p0: np.ndarray, m0: np.ndarray, p1: np.ndarray, m1: np.ndarray
) -> np.ndarray:
    """Points of the cubic Hermite curve from `p0` (tangent `m0`) to `p1`
    (tangent `m1`) at parameters `t`."""
    h00 = 1 - 3 * t**2 + 2 * t**3
    h10 = t - 2 * t**2 + t**3
    h01 = 3 * t**2 - 2 * t**3
    h11 = -(t**2) + t**3
    return h00[:, None] * p0 + h10[:, None] * m0 + h11[:, None] * m1 + h01[:, None] * p1


def _min_bend_radius(points: np.ndarray) -> float:
    """The smallest radius of curvature along `points` (an ``(N, 2)`` array),
    as gdsfactory9's `Path.curvature`: the curvature is the gradient of the
    tangent angle against arc length, and the bend radius its reciprocal."""
    x = points[:, 0]
    y = points[:, 1]
    dx = np.diff(x)
    dy = np.diff(y)
    ds = np.sqrt(dx**2 + dy**2)
    s = np.cumsum(ds)
    theta = np.arctan2(dy, dx)
    dtheta = np.diff(theta)
    dtheta[dtheta > np.pi] -= 2 * np.pi
    dtheta[dtheta < -np.pi] += 2 * np.pi
    theta = np.concatenate([[0], np.cumsum(dtheta)]) + theta[0]
    if len(ds) <= 1:
        curvature = np.array([np.inf])
    elif len(ds) == 2:
        curvature = np.nan_to_num(np.gradient(theta, s, edge_order=1), nan=np.inf)
    else:
        curvature = np.gradient(theta, s, edge_order=2)
    return float(np.min(1 / np.abs(curvature)))


def _default_tangents(
    radius: float, angle: float, width1: float, width2: float
) -> tuple[float, float]:
    """Geometric defaults for a single turn of at most 180 degrees."""
    # A cubic matching a circular arc at its midpoint has tangent
    # magnitude 4 R tan(angle / 4). Normalize the 15 um design by this
    # factor to scale it for smaller angles and other radii.
    q = float(np.tan(np.deg2rad(angle) / 4))
    # For a U-turn the midpoint height is exactly the tangent / 4.
    # Put each wall at its own radius there to keep neighbouring
    # racetrack turns apart. Blend the two rules for obtuse bends.
    blend = max(0.0, (angle - 90) / 90)
    quarter = (1 - blend) * (radius / 15) * (q / np.tan(np.pi / 8))
    half = blend * q
    return (
        26.5 * quarter + (4 * radius - width1 - width2) * half,
        30.0 * quarter + (4 * radius + width1 + width2) * half,
    )


def _wall(
    start: float, end: float, magnitude: float, angle: float, npoints: int, pieces: int
) -> np.ndarray:
    """Sample a wall at the requested radii with a common tangent at each join."""
    angles = np.linspace(0, np.deg2rad(angle), pieces + 1)
    radii = np.linspace(start, end, pieces + 1)
    points = radii[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    tangents = magnitude * np.column_stack((-np.sin(angles), np.cos(angles)))
    t = np.linspace(0, pieces, npoints)
    samples = np.split(t, np.searchsorted(t, np.arange(1, pieces), side="right"))
    return np.vstack(
        [
            _hermite(
                part - i,
                points[i],
                tangents[i],
                points[i + 1],
                tangents[i + 1],
            )
            for i, part in enumerate(samples)
        ]
    )


def _is_hermite(bend: gf.Component) -> bool:
    return (bend.reference or {}).get("definition") in (
        gf.c.bend_modified_hermite.cell_name,
        gf.c.bend_modified_hermite_all_angle.cell_name,
    )


def _hermite_bus(
    inner: gt.ComponentSpecOrComponent,
    angle: float,
    gap: float,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    """The bus following the outer wall of a 90 degree modified Hermite bend."""
    bend = gf.get_component(inner)
    xs = gf.get_cross_section(cross_section)
    params = dict(bend.settings)
    if len(xs.core_bands) != 1:
        raise ValueError("the Hermite bus needs a single core")
    index = xs.core_bands[0]
    _, low, high = xs.bands()[index]
    if abs(high + low) > 1e-9 or dict(xs.simplify).get(index):
        raise ValueError("the Hermite bus needs a centred, unsimplified core")
    if gap <= bend.kcl.dbu:
        raise ValueError("the Hermite coupling gap must exceed one database unit")
    if params["angle"] != 90 or not (0 < angle <= 90 and gap > 0):
        raise ValueError(
            "expected a quarter turn, positive gap and coverage in (0, 180]"
        )
    # Its two walls are independent cubic curves. A centre line offset
    # assumes constant width and can cut through the wider middle.
    r = params["radius"]
    w1, w2 = bend["o1"].width, bend["o2"].width
    m = params["outer_tangent_magnitude"]
    if m is None:
        _, m = _default_tangents(r, 90, w1, w2)
    p0, p1 = np.array([0, -w1 / 2]), np.array([r + w2 / 2, r])
    m0, m1 = np.array([m, 0]), np.array([0, m])
    t = np.linspace(0, 1, params["npoints"])
    wall = _hermite(t, p0, m0, p1, m1)
    # Analytic tangent of the same cubic, in the west-entry frame.
    v = (
        (6 * t * (1 - t))[:, None] * (p1 - p0)
        + ((1 - t) * (1 - 3 * t))[:, None] * m0
        + (t * (3 * t - 2))[:, None] * m1
    )
    heading = np.arctan2(v[:, 1], v[:, 0])
    if len(t) < 3 or np.any(np.diff(heading) <= 0):
        raise ValueError("the outer Hermite wall needs increasing tangent angles")
    distance = gap + xs.width / 2
    normals = np.column_stack((np.sin(heading), -np.cos(heading)))
    bus = wall + distance * normals
    theta = np.radians(angle)
    if angle < 90:
        i = int(np.searchsorted(heading, theta))
        part = (theta - heading[i - 1]) / (heading[i] - heading[i - 1])
        end = bus[i - 1] + part * (bus[i] - bus[i - 1])
        bus = np.asarray(geometry._distinct(np.vstack((bus[:i], end))))
    else:
        i = len(heading) - 1
    # Between two samples the normal offset projected onto their
    # bisector loses d * (1 - cos(turn / 2)). At the cut the tangent
    # also has to clear the remainder of the inner wall.
    normal = np.array([np.sin(theta), -np.cos(theta)])
    lost = distance * (1 - np.cos(np.diff(heading[: i + 1]).max() / 2))
    deficit = (wall @ normal).max() + distance - bus[-1] @ normal
    if len(bus) < 2 or lost > bend.kcl.dbu or abs(deficit) > 2 * bend.kcl.dbu:
        raise ValueError("increase npoints to resolve the Hermite coupling gap")
    bus[-1] += max(0.0, deficit) * normal
    bus[:, 1] += w1 / 2 + distance
    if not params["allow_min_radius_violation"]:
        validate_radius(xs, _min_bend_radius(wall) + distance)
    c = gf.ComponentAllAngle("_hermite_bus")
    geometry.sweep(c, bus.tolist(), xs, 0, angle)
    return c


def bend_modified_hermite(
    radius: float = 15.0,
    angle: float = 90.0,
    inner_tangent_magnitude: float | None = None,
    outer_tangent_magnitude: float | None = None,
    npoints: int = 100,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
    width: float | None = None,
) -> gf.Component:
    """Modified Hermite curve, described in "Low-Loss Silicon Nitride Bent Waveguides at O-Band with Modified Hermite Curves", Donghao Li et al, <https://www.mdpi.com/2304-6732/13/2/175> .

    The 15 um, 90 degree reference design uses Table 3 of the paper.

    The automatic tangents give a geometric starting point. Pass explicit
    magnitudes for a design optimized for a particular waveguide.

    Args:
        radius: effective bend radius
        angle: angle, in degrees.
        inner_tangent_magnitude: inner-wall tangent length, automatic if omitted.
        outer_tangent_magnitude: outer-wall tangent length, automatic if omitted.
        npoints: number of points to use for the inner wall of the curve, and the outer wall.
        width: common port width. Defaults to cross_section.width.
        width1: input width. Overrides width.
        width2: output width. Overrides width.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        port1: name of input port.
        port2: name of output port.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        The 90 degree defaults scale with radius. A half turn sets
        each wall's midpoint at its mean radius. Fully automatic bends
        above 180 degrees use two equal turns with a shared tangent.
        A bend whose inner and outer edges are separate Hermite curves, from
        `width1` at `(radius, 0)` heading north to `width2` at `angle`
        (`width1`/`width2` fall back to `width`, and an explicit `0.0`
        is a zero width). `o1` faces south.
    """
    return _bend_modified_hermite(
        radius=radius,
        angle=angle,
        inner_tangent_magnitude=inner_tangent_magnitude,
        outer_tangent_magnitude=outer_tangent_magnitude,
        npoints=npoints,
        width1=width1,
        width2=width2,
        width=width,
        cross_section=cross_section,
        layer=layer,
        port1=port1,
        port2=port2,
        allow_min_radius_violation=allow_min_radius_violation,
    )


def _bend_modified_hermite(
    radius: float = 15.0,
    angle: float = 90.0,
    inner_tangent_magnitude: float | None = None,
    outer_tangent_magnitude: float | None = None,
    npoints: int = 100,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
    component: gf.Component | None = None,
    width: float | None = None,
) -> gf.Component:
    """`bend_modified_hermite`, built into `component` (a `ComponentAllAngle` for the
    all-angle variant, issue #29) when one is given."""
    cross_section = resolve_profile(cross_section, layer=layer, default="strip")
    if radius <= 0:
        raise ValueError(f"Error: radius must be positive, but it is {radius}.")
    if not 0 < angle < 360:
        raise ValueError(
            f"Error: angle must be between 0 and 360 exclusive, but angle is {angle}."
        )
    layer, default_width = core(cross_section)
    width = default_width if width is None else width
    width1 = width if width1 is None else width1
    width2 = width if width2 is None else width2
    # tan(angle / 4) diverges near a full revolution. Split automatic
    # reflex bends into two equal turns, keeping explicit designs intact.
    automatic = inner_tangent_magnitude is None and outer_tangent_magnitude is None
    pieces = 2 if angle > 180 and automatic else 1
    if angle > 180 and not automatic:
        default_inner, default_outer = 26.5, 30.0
    else:
        default_inner, default_outer = _default_tangents(
            radius, angle / pieces, width1, width2
        )
    inner = _wall(
        radius - width1 / 2,
        radius - width2 / 2,
        default_inner if inner_tangent_magnitude is None else inner_tangent_magnitude,
        angle,
        npoints,
        pieces,
    )
    outer = _wall(
        radius + width1 / 2,
        radius + width2 / 2,
        default_outer if outer_tangent_magnitude is None else outer_tangent_magnitude,
        angle,
        npoints,
        pieces,
    )
    middle = (inner + outer) / 2
    min_bend_radius = _min_bend_radius(middle)
    c = gf.Component("bend_modified_hermite") if component is None else component
    c.add_polygon(
        [tuple(p) for p in np.concatenate((inner, outer[::-1])).tolist()], layer
    )
    c.add_port(port1, *middle[0].tolist(), 270, profile(cross_section, width1, layer))
    c.add_port(
        port2,
        *middle[-1].tolist(),
        (90 + angle) % 360,
        profile(cross_section, width2, layer),
    )
    c.info["length"] = geometry.path_length([tuple(p) for p in middle.tolist()])
    if not allow_min_radius_violation:
        validate_radius(cross_section, min_bend_radius)
    return c


def bend_modified_hermite_s(
    radius: float = 15.0,
    inner_tangent_magnitude: float = 26.5,
    outer_tangent_magnitude: float = 30.0,
    npoints: int = 100,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
    *,
    bend_modified_hermite: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Sbend made of 2 modified Hermite bends.

    Args:
        radius: effective bend radius
        inner_tangent_magnitude: a1 parameter from Li et al.
        outer_tangent_magnitude: a2 parameter from Li et al.
        npoints: number of points to use for the inner wall of the curve, and the outer wall.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        width: width  at input and output (the width generally varies in the interior of the bend). Defaults to cross_section.width.
        port1: name of input port.
        port2: name of output port.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        An S-bend of two 90-degree modified-Hermite bends, the second mirrored
        so it ends parallel to where it started.
    """
    cross_section = resolve_profile(
        cross_section, layer=layer, width=width, default="strip"
    )
    c = gf.Component("bend_modified_hermite_s")
    bend = gf.get_cell(bend_modified_hermite)(
        radius=radius,
        angle=90.0,
        inner_tangent_magnitude=inner_tangent_magnitude,
        outer_tangent_magnitude=outer_tangent_magnitude,
        npoints=npoints,
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
    )
    first = c << bend
    second = (c << bend).connect("o1", first["o2"], mirror=True)
    c.add_port(port1, port=first["o1"])
    c.add_port(port2, port=second["o2"])
    return c


def bend_modified_hermite180(
    radius: float = 15.0,
    angle: float = 180.0,
    inner_tangent_magnitude: float = 26.5,
    outer_tangent_magnitude: float = 30.0,
    npoints: int = 100,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    bend_modified_hermite: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`bend_modified_hermite` through 180 degrees.

    Args:
        radius: effective bend radius
        angle: angle, in degrees.
        inner_tangent_magnitude: a1 parameter from Li et al.
        outer_tangent_magnitude: a2 parameter from Li et al.
        npoints: number of points to use for the inner wall of the curve, and the outer wall.
        width1: width to use at input. Defaults to cross_section.width.
        width2: width to use at output. Defaults to cross_section.width.
        cross_section: spec (CrossSection, string or dict).
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("bend_modified_hermite180")
    bend = gf.get_cell(bend_modified_hermite)(
        radius=radius,
        angle=angle,
        inner_tangent_magnitude=inner_tangent_magnitude,
        outer_tangent_magnitude=outer_tangent_magnitude,
        npoints=npoints,
        width1=width1,
        width2=width2,
        cross_section=cross_section,
    )
    c.add_ports((c << bend).ports)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def bend_modified_hermite_all_angle(
    radius: float = 15.0,
    angle: float = 90.0,
    inner_tangent_magnitude: float | None = None,
    outer_tangent_magnitude: float | None = None,
    npoints: int = 100,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
    width: float | None = None,
    *,
    bend_modified_hermite: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Modified Hermite curve, described in "Low-Loss Silicon Nitride Bent Waveguides at O-Band with Modified Hermite Curves", Donghao Li et al, <https://www.mdpi.com/2304-6732/13/2/175> .

    The 15 um, 90 degree reference design uses Table 3 of the paper.

    This is the all_angle version that can handle angles that aren't integer multiples of 90 degrees.


    The automatic tangents give a geometric starting point. Pass explicit
    magnitudes for a design optimized for a particular waveguide.

    Args:
        radius: effective bend radius
        angle: angle, in degrees.
        inner_tangent_magnitude: inner-wall tangent length, automatic if omitted.
        outer_tangent_magnitude: outer-wall tangent length, automatic if omitted.
        npoints: number of points to use for the inner wall of the curve, and the outer wall.
        width: common port width. Defaults to cross_section.width.
        width1: input width. Overrides width.
        width2: output width. Overrides width.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        port1: name of input port.
        port2: name of output port.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        The 90 degree defaults scale with radius. A half turn sets
        each wall's midpoint at its mean radius. Fully automatic bends
        above 180 degrees use two equal turns with a shared tangent.
        gdsfactory9's `bend_modified_hermite_all_angle`: `bend_modified_hermite`
        with an arbitrary angle, swept point by
        point (issue #29): its polygons and
        ports keep their exact coordinates, so a parent that places it off
        grid rounds them once.
    """
    cross_section = resolve_profile(cross_section, layer=layer, default="strip")
    c = _bend_modified_hermite(
        radius=radius,
        angle=angle,
        inner_tangent_magnitude=inner_tangent_magnitude,
        outer_tangent_magnitude=outer_tangent_magnitude,
        npoints=npoints,
        width1=width1,
        width2=width2,
        width=width,
        cross_section=cross_section,
        port1=port1,
        port2=port2,
        allow_min_radius_violation=allow_min_radius_violation,
        component=gf.ComponentAllAngle("bend_modified_hermite_all_angle"),
    )
    # gdsfactory's all-angle bends record no info.
    c.info.clear()
    return c
