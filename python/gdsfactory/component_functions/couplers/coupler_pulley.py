"""couplers.coupler_pulley: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["coupler_pulley"]


def _cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    n: int,
) -> list[tuple[float, float]]:
    t = np.linspace(0, 1, n)[:, None]
    return (
        (1 - t) ** 3 * np.array(p0)
        + 3 * (1 - t) ** 2 * t * np.array(p1)
        + 3 * (1 - t) * t**2 * np.array(p2)
        + t**3 * np.array(p3)
    )


def coupler_pulley(
    radius: float = 10.0,
    ring_width: float | None = 0.0,
    gap: float = 0.2,
    coupling_angle: float = 60.0,
    wg_length: float = 40.0,
    wg_height: float = 10.0,
    n_segments: int = 128,
    layer: gt.LayerSpec = "WG",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns a disc or ring with a pulley-coupled waveguide.

    A waveguide wraps symmetrically around the top of a disc/ring
    over coupling_angle degrees. Bezier S-curves (following the CNST
    discPulley construction, eq. 2.22) route the waveguide from the
    coupling arc down to horizontal exits on both sides.

    Args:
        radius: radius of the disc, or outer radius of the ring.
        ring_width: width of the ring annulus. None for a solid disc.
        gap: gap between the waveguide inner edge and the disc/ring.
        coupling_angle: total wrap angle in degrees (symmetric about top).
        wg_length: horizontal half-length of the waveguide from the disc center to the exit end. Controls S-curve extent. Corresponds to CNST parameter L.
        wg_height: vertical drop from disc center to exit waveguide level. Corresponds to CNST parameter H.
        n_segments: number of points for each curved section.
        layer: layer spec for the disc/ring.
        cross_section: cross-section spec for the coupling waveguide.

    Notes:
        A pulley coupler: a disc of `radius` (a ring of `ring_width`, if not 0)
        with a bus wrapping `coupling_angle` of its top, `gap` away, then
        Bezier curves down `wg_height` to straight exits (`o1` west, `o2`
        east).
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("coupler_pulley")
    lay = get_layer(layer)
    _, width = core(cross_section)
    half = np.radians(coupling_angle / 2)
    wg_r = radius + gap + width / 2
    theta = np.linspace(0, 2 * np.pi, n_segments * 2, endpoint=False)
    disc = np.column_stack([radius * np.cos(theta), radius * np.sin(theta)])
    if ring_width:
        inner = radius - ring_width
        disc = np.vstack(
            [
                disc,
                np.column_stack(
                    [inner * np.cos(theta[::-1]), inner * np.sin(theta[::-1])]
                ),
            ]
        )
    c.add_polygon([tuple(p) for p in disc.tolist()], lay)
    theta_arc = np.linspace(np.pi / 2 + half, np.pi / 2 - half, n_segments)
    arc_centre = np.column_stack([wg_r * np.cos(theta_arc), wg_r * np.sin(theta_arc)])
    L = wg_length
    drop = wg_height + wg_r * np.sin(half)
    reach = np.sqrt(drop**2 + L**2)
    curves = {}
    for name, angle, sign in (
        ("left", np.pi / 2 + half, -1),
        ("right", np.pi / 2 - half, 1),
    ):
        p1 = np.array([wg_r * np.cos(angle), wg_r * np.sin(angle)])
        p2 = np.array([sign * L, -wg_height])
        tangent = np.array([sign * np.sin(angle), -sign * np.cos(angle)])
        curves[name] = _cubic_bezier(
            tuple(p1),
            tuple(p1 + reach / 4 * tangent),
            (p2[0] - sign * L / 2, p2[1]),
            tuple(p2),
            n_segments,
        )
    centre_line = np.vstack(
        [
            np.array([[-L - 5, -wg_height], [-L, -wg_height]]),
            curves["left"][::-1][1:],
            arc_centre[1:],
            curves["right"][1:],
            np.array([[L + 5, -wg_height]]),
        ]
    )
    geometry.sweep(c, [tuple(p) for p in centre_line.tolist()], cross_section, 0, 0)
    return c
