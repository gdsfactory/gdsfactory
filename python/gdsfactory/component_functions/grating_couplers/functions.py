"""grating_couplers.functions: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core


def _snap(values: np.typing.ArrayLike) -> np.ndarray:
    """gdsfactory9's `snap_to_grid` at 1 nm (half up)."""
    return 1e-3 * np.floor(np.asarray(values, dtype=np.float64) / 1e-3 + 0.5)


def _ellipse_arc(
    a: float,
    b: float,
    x0: float,
    theta_min: float,
    theta_max: float,
    angle_step: float = 0.5,
) -> np.ndarray:
    theta = np.arange(theta_min, theta_max + angle_step, angle_step) * np.pi / 180
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    points = np.empty((cos_theta.size, 2))
    points[:, 0] = a * cos_theta + x0
    points[:, 1] = b * sin_theta
    return _snap(points)


def _snap_angle(a: float) -> int:
    a = a % 360
    if -45 < a < 45:
        return 0
    if 45 < a < 135:
        return 90
    if 135 < a < 225:
        return 180
    if 225 < a < 315:
        return 270
    return 0


def _extrude_path(
    points: np.ndarray,
    width: float,
    with_manhattan_facing_angles: bool = True,
    spike_length: float = 0.0,
) -> np.ndarray:
    """gdsfactory9's `extrude_path`: a polygon `width` wide along `points`,
    with optional spikes at its ends, on the 1 nm grid."""
    count = len(points)
    deltas = np.diff(points, axis=0, append=points[:1])
    angles = np.arctan2(deltas[:, 1], deltas[:, 0])
    degrees = angles * (180.0 / np.pi)
    start = degrees[0] + 180.0
    end = degrees[-2]
    if with_manhattan_facing_angles:
        start, end = _snap_angle(start), _snap_angle(end)
    a2 = angles * 0.5
    a1 = np.roll(a2, 1)
    a2[-1] = end * (np.pi / 180.0) - a2[-2]
    a1[0] = start * (np.pi / 180.0) - a1[1]
    a_plus = a2 + a1
    cos_a_min = np.cos(a2 - a1)
    scale = 0.5 * width
    offsets = np.empty((count, 2))
    offsets[:, 0] = -np.sin(a_plus) / cos_a_min * scale
    offsets[:, 1] = np.cos(a_plus) / cos_a_min * scale
    forward = points + offsets
    backward = (points - offsets)[::-1]
    if spike_length:
        a_start, a_end = start * (np.pi / 180.0), end * (np.pi / 180.0)
        pts = np.empty((2 * count + 2, 2))
        pts[0, 0] = points[0, 0] + spike_length * np.cos(a_start)
        pts[0, 1] = points[0, 1] + spike_length * np.sin(a_start)
        pts[1 : count + 1] = forward
        pts[count + 1, 0] = points[-1, 0] + spike_length * np.cos(a_end)
        pts[count + 1, 1] = points[-1, 1] + spike_length * np.sin(a_end)
        pts[count + 2 :] = backward
    else:
        pts = np.empty((2 * count, 2))
        pts[:count] = forward
        pts[count:] = backward
    pts /= 1e-3
    np.round(pts, out=pts)
    pts *= 1e-3
    return pts


def _tooth(
    ap: float,
    bp: float,
    xp: float,
    width: float,
    taper_angle: float,
    spiked: bool = True,
    angle_step: float = 1.0,
) -> np.ndarray:
    """One elliptical tooth: an arc of the ellipse `(ap, bp)` at `xp`,
    `width` wide, spiked at its ends."""
    backbone = _ellipse_arc(ap, bp, xp, -taper_angle / 2, taper_angle / 2, angle_step)
    return _extrude_path(
        backbone,
        width,
        with_manhattan_facing_angles=False,
        spike_length=width / 3 if spiked else 0.0,
    )


def _taper_points(
    a: float,
    b: float,
    x0: float,
    taper_length: float,
    taper_angle: float,
    wg_width: float,
    angle_step: float = 1.0,
) -> np.ndarray:
    """The elliptical taper: the waveguide end at `x0`, then the arc."""
    arc = _ellipse_arc(
        a, b, taper_length, -taper_angle / 2, taper_angle / 2, angle_step
    )
    return np.vstack(([[x0, wg_width / 2], [x0, -wg_width / 2]], arc))


def _polygon(c: gf.Component, layer: gt.LayerSpec, points: np.ndarray) -> None:
    c.add_polygon([tuple(p) for p in np.asarray(points).tolist()], layer)


def _arbitrary(
    name: str,
    gaps: Sequence[float] | np.ndarray,
    widths: Sequence[float] | np.ndarray,
    taper_length: float,
    taper_angle: float,
    wavelength: float,
    fiber_angle: float,
    nclad: float,
    layer_slab: gt.LayerSpec,
    layer_grating: gt.LayerSpec | None,
    taper_to_slab_offset: float,
    spiked: bool,
    bias_gap: float,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    """gdsfactory9's `grating_coupler_elliptical_arbitrary`: one elliptical
    tooth per `(gap, width)`, each on the ellipse matched to its period."""
    layer_wg, wg_width = core(cross_section)
    grating = get_layer(layer_grating) if layer_grating else layer_wg
    sthc = np.sin(fiber_angle * np.pi / 180)
    gaps = _snap(np.array(gaps) + bias_gap)
    widths = _snap(np.array(widths) - bias_gap)
    periods = [g + w for g, w in zip(gaps, widths)]
    neffs = [wavelength / p + nclad * sthc for p in periods]
    ds = [neff**2 - nclad**2 * sthc**2 for neff in neffs]
    a1s = [round(wavelength * neff / d, 3) for neff, d in zip(neffs, ds)]
    b1s = [round(wavelength / np.sqrt(d), 3) for d in ds]
    x1s = [round(wavelength * nclad * sthc / d, 3) for d in ds]
    xis = np.add(taper_length + np.cumsum(periods), -widths / 2)
    c = gf.Component(name)
    for a1, b1, x1, p, width in zip(a1s, b1s, x1s, np.divide(xis, periods), widths):
        _polygon(
            c,
            grating,
            _tooth(p * a1, p * b1, p * x1, float(width), taper_angle, spiked=spiked),
        )
    p = taper_length / periods[0]
    a_taper, b_taper, x_taper = p * a1s[0], p * b1s[0], p * x1s[0]
    x_output = a_taper + x_taper - taper_length + widths[0] / 2
    reach = (
        x_taper if grating == layer_wg else x_taper + np.sum(widths) + np.sum(gaps) + 1
    )
    _polygon(
        c,
        layer_wg,
        _taper_points(a_taper, b_taper, x_output, reach, taper_angle, wg_width),
    )
    c.add_port("o1", float(x_output), 0, 180, cross_section)
    if layer_slab:
        xmax = c.xmax + 0.5
        half = (c.ysize + 2.0) / 2
        c.add_rectangle(
            get_layer(layer_slab),
            taper_length + taper_to_slab_offset,
            -half,
            xmax,
            half,
        )
    c.add_port("o2", float((taper_length + xis[-1]) / 2), 0, 0, gf.rect(layer_wg, 10.0))
    return c


__all__ = []
