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


def bend_modified_hermite(
    radius: float = 15.0,
    angle: float = 90.0,
    inner_tangent_magnitude: float = 26.5,
    outer_tangent_magnitude: float = 30.0,
    npoints: int = 100,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Modified Hermite curve, described in "Low-Loss Silicon Nitride Bent Waveguides at O-Band with Modified Hermite Curves", Donghao Li et al, <https://www.mdpi.com/2304-6732/13/2/175> .

    Default parameters are taken from Table 3 of <https://www.mdpi.com/2304-6732/13/2/175> .

    Note that the default inner_tangent_magnitude and outer_tangent_magnitude parameters will need to be changed if you change radius or angle, as optimal values for those parameters depend on radius and angle.

    Args:
        radius: effective bend radius
        angle: angle, in degrees.
        inner_tangent_magnitude: a1 parameter from Li et al.
        outer_tangent_magnitude: a2 parameter from Li et al.
        npoints: number of points to use for the inner wall of the curve, and the outer wall.
        width1: width to use at input. Defaults to cross_section.width.
        width2: width to use at output. Defaults to cross_section.width.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        port1: name of input port.
        port2: name of output port.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        A bend whose inner and outer edges are separate Hermite curves, from
        `width1` at `(radius, 0)` heading north to `width2` at `angle`
        (`width1`/`width2` None mean the cross-section's width; an explicit `0.0`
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
        cross_section=cross_section,
        layer=layer,
        port1=port1,
        port2=port2,
        allow_min_radius_violation=allow_min_radius_violation,
    )


def _bend_modified_hermite(
    radius: float = 15.0,
    angle: float = 90.0,
    inner_tangent_magnitude: float = 26.5,
    outer_tangent_magnitude: float = 30.0,
    npoints: int = 100,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
    component: gf.Component | None = None,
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
    layer, width = core(cross_section)
    width1 = width if width1 is None else width1
    width2 = width if width2 is None else width2
    a = np.deg2rad(angle)
    end_point = np.array([np.cos(a), np.sin(a)])
    end_tangent = np.array([-np.sin(a), np.cos(a)])
    t = np.linspace(0, 1, npoints)
    inner = _hermite(
        t,
        np.array([radius - width1 / 2, 0]),
        np.array([0, inner_tangent_magnitude]),
        (radius - width2 / 2) * end_point,
        inner_tangent_magnitude * end_tangent,
    )
    outer = _hermite(
        t,
        np.array([radius + width1 / 2, 0]),
        np.array([0, outer_tangent_magnitude]),
        (radius + width2 / 2) * end_point,
        outer_tangent_magnitude * end_tangent,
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
    inner_tangent_magnitude: float = 26.5,
    outer_tangent_magnitude: float = 30.0,
    npoints: int = 100,
    width1: float | None = None,
    width2: float | None = None,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    port1: str = "o1",
    port2: str = "o2",
    allow_min_radius_violation: bool = False,
    *,
    bend_modified_hermite: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Modified Hermite curve, described in "Low-Loss Silicon Nitride Bent Waveguides at O-Band with Modified Hermite Curves", Donghao Li et al, <https://www.mdpi.com/2304-6732/13/2/175> .

    Default parameters are taken from Table 3 of <https://www.mdpi.com/2304-6732/13/2/175> .

    This is the all_angle version that can handle angles that aren't integer multiples of 90 degrees.


    Note that the default inner_tangent_magnitude and outer_tangent_magnitude parameters will need to be changed if you change radius or angle, as optimal values for those parameters depend on radius and angle.

    Args:
        radius: effective bend radius
        angle: angle, in degrees.
        inner_tangent_magnitude: a1 parameter from Li et al.
        outer_tangent_magnitude: a2 parameter from Li et al.
        npoints: number of points to use for the inner wall of the curve, and the outer wall.
        width1: width to use at input. Defaults to cross_section.width.
        width2: width to use at output. Defaults to cross_section.width.
        cross_section: spec (CrossSection, string or dict).
        layer: layer to use. Defaults to cross_section.layer.
        port1: name of input port.
        port2: name of output port.
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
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
        cross_section=cross_section,
        port1=port1,
        port2=port2,
        allow_min_radius_violation=allow_min_radius_violation,
        component=gf.ComponentAllAngle("bend_modified_hermite_all_angle"),
    )
    # gdsfactory's all-angle bends record no info.
    c.info.clear()
    return c
