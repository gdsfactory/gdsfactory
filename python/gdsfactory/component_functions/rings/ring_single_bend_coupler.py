"""rings.ring_single_bend_coupler: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.cross_section.utils import validate_radius

__all__ = ["coupler_bend", "coupler_ring_bend", "ring_single_bend_coupler"]


def _check_gap(inner: np.ndarray, outer: np.ndarray, gap: float, dbu: float) -> None:
    """Reject coarse samples that open up the bus even if its minimum gap fits."""
    # At the mitres the edges have matching samples. The clipped end
    # can lie between two samples, so project it onto the last segment.
    inner = np.rint(inner / dbu)
    outer = np.rint(outer / dbu)
    i = len(outer) - 1
    widths = np.linalg.norm(outer[:-1] - inner[:i], axis=1)
    segment = inner[i] - inner[i - 1]
    delta = outer[-1] - inner[i - 1]
    fraction = np.clip((delta @ segment) / max(1, segment @ segment), 0, 1)
    end_width = np.linalg.norm(delta - fraction * segment)
    # Allow one database unit per facing edge for rounding.
    samples = np.append(widths, end_width)
    if samples.min() == 0:
        raise ValueError("the coupling gap closes on the database grid")
    if np.abs(samples - gap / dbu).max() > 2 + 1e-9:
        raise ValueError("increase npoints to resolve the coupling gap")


def _offset(points: np.ndarray, distance: float, angle: float) -> np.ndarray:
    return gf.path._offset_curve_from_directions(
        points,
        np.full(len(points), distance),
        *gf.path._compute_offset_directions(points),
        start_angle=0.0,
        end_angle=angle,
    )


def _parallel_curve(
    points: np.ndarray,
    angle: float,
    gap: float,
    inner_width: float,
    outer_width: float,
    dbu: float,
) -> np.ndarray:
    """Offset the part of the bend that turns from zero to `angle` degrees."""
    clearance = gap + outer_width / 2
    spacing = clearance + inner_width / 2
    delta = np.diff(points, axis=0)
    headings = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    if len(points) < 3 or np.any(np.diff(headings) < -1e-7):
        raise ValueError("the coupling bend needs a sampled quarter turn")
    # Offset the full turn first. Cutting the inner path near a vertex
    # and then offsetting it can reverse the last, very short segment.
    edge = _offset(points, inner_width / 2, 90.0)
    bus = _offset(points, spacing, 90.0)
    theta = np.radians(angle)
    if angle < 90:
        # Coverage specifies the tangent, not a fraction of the arc length.
        tangents = np.r_[0.0, (headings[1:] + headings[:-1]) / 2, np.pi / 2]
        i = int(np.searchsorted(tangents, theta))
        t = (theta - tangents[i - 1]) / (tangents[i] - tangents[i - 1])
        end = bus[i - 1] + t * (bus[i] - bus[i - 1])
        bus = np.asarray(geometry._distinct(np.vstack((bus[:i], end))))
        if np.linalg.norm(bus[-1] - bus[0]) < dbu:
            raise ValueError("the coupling angle is too small to resolve")
    # The escape tangent must clear the whole inner edge, including
    # the part of the bend past the cut.
    normal = np.array([np.sin(theta), -np.cos(theta)])
    deficit = (edge @ normal).max() + clearance - bus[-1] @ normal
    bus[-1] += max(0.0, deficit) * normal
    bus[:, 1] += spacing
    facing = _offset(bus, -outer_width / 2, angle)
    _check_gap(edge + (0, spacing), facing, gap, dbu)
    return bus


def _coupler_bend_outer(
    bend: gt.ComponentSpecOrComponent,
    radius: float,
    angle: float,
    gap: float,
    cross_section_inner: gf.cross_section.CrossSectionSpec,
    cross_section_outer: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    """The bus beside a quarter turn, ending at the escape tangent."""
    xi = gf.get_cross_section(cross_section_inner)
    xo = gf.get_cross_section(cross_section_outer)
    if not (0 < angle <= 90 and gap > 0):
        raise ValueError(
            "expected positive coupler_gap and coverage in (0, 180] degrees"
        )
    for xs in (xi, xo):
        bands = xs.core_bands
        if len(bands) != 1:
            raise ValueError("a parallel coupler needs one core per guide")
        layer, low, high = xs.bands()[bands[0]]
        if sum(other == layer for other, _, _ in xs.bands()) != 1:
            raise ValueError("expected one coupling core outline on its layer")
        if abs(low + high) > 1e-9 or dict(xs.simplify).get(bands[0]):
            raise ValueError("the coupling core must be centred and unsimplified")

    inner = gf.get_component(bend, radius=radius, angle=90.0, cross_section=xi)
    settings = dict(inner.settings)
    if not np.isclose(inner["o1"].width, xi.width) or inner["o1"].layer != xi.layer:
        raise ValueError("set the coupling widths and layers on the two cross sections")
    if not np.allclose(inner["o2"].center, (radius, radius), atol=1e-8):
        raise ValueError(
            "curved couplers require a 90 degree bend with_arc_floorplan=True"
        )
    # A cached quarter turn can have grid-rounded vertices. Resample the
    # same curve to keep the exit tangent independent of the cache state.
    p, n = settings["p"], settings["npoints"]
    if (inner.reference or {}).get("definition") == gf.c.bend_euler_all_angle.cell_name:
        step = settings.get("angular_step")
        curve = gf.path.euler(
            radius=radius,
            angle=90,
            p=p,
            use_eff=True,
            npoints=None if step is not None else n or None,
            angular_step=step,
        )
        points, minimum = curve.points, curve.info["Rmin"]
    else:
        points, minimum = geometry.topic(radius, 90, p, n)
    if not settings["allow_min_radius_violation"]:
        validate_radius(xo, minimum + gap + (xi.width + xo.width) / 2)
    bus = _parallel_curve(
        np.asarray(geometry._distinct(points)),
        angle,
        gap,
        xi.width,
        xo.width,
        inner.kcl.dbu,
    )
    c = gf.ComponentAllAngle("_coupler_bend_outer")
    geometry.sweep(c, bus.tolist(), xo, 0, angle)
    return c


def coupler_bend(
    radius: float | None = 0.0,
    coupler_gap: float = 0.2,
    coupling_angle_coverage: float = 120.0,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_circular_all_angle",
    bend_output: gt.ComponentSpecOrComponent = "bend_euler",
    *,
    _coupler_bend_outer: gt.ComponentSpecOrComponent = "_coupler_bend_outer",
) -> gf.Component:
    """Compact curved coupler with bezier escape.

    Args:
        radius: um.
        coupler_gap: um.
        coupling_angle_coverage: degrees.
        cross_section_inner: spec inner bend.
        cross_section_outer: spec outer bend.
        bend: for bend.
        bend_output: for bend.

    ```text
            r   4
            |   |
            |  / ___3
            | / /
        2____/ /
        1_____/
    ```

    Notes:
        A compact curved coupler: an inner 90-degree bend and a shallower outer
        one over a `coupling_angle_coverage` arc, the outer escaping through a
        `bend_output` bend. Ports `o1`/`o2` at the outer/inner starts, `o3`/`o4` at
        their ends. The bends are placed off-grid. With the built-in
        all-angle Euler and TOPIC bends, the bus follows a normal offset
        of the inner bend up to half the coverage angle. This requires
        a positive gap, coverage up to 180 degrees and centred cores.
    """
    cross_section_inner = gf.get_cross_section(cross_section_inner)
    cross_section_outer = gf.get_cross_section(cross_section_outer)
    c = gf.Component("coupler_bend")
    xi, xo = cross_section_inner, cross_section_outer
    angle_inner = 90.0
    angle_outer = coupling_angle_coverage / 2
    spacing = coupler_gap + core(xo)[1] / 2 + core(xi)[1] / 2
    radius = radius or 10.0

    bend_inner_right = gf.get_component(
        bend, radius=radius, cross_section=xi, angle=angle_inner
    )
    # Only concentric arcs can use the same radius increment at every
    # angle. A separately generated shorter Euler or TOPIC bend eases out
    # too early and can run through the inner guide.
    follows_inner = (bend_inner_right.reference or {}).get("definition") in (
        gf.c.bend_euler_all_angle.cell_name,
        gf.c.bend_topic_all_angle.cell_name,
    )
    if follows_inner:
        bend_output_right = gf.get_cell(_coupler_bend_outer)(
            bend=bend_inner_right,
            radius=radius,
            angle=angle_outer,
            gap=coupler_gap,
            cross_section_inner=xi,
            cross_section_outer=xo,
        )
    else:
        bend_output_right = gf.get_component(
            bend, radius=radius + spacing, cross_section=xo, angle=angle_outer
        )
    bend_inner_ref = c.add_ref(bend_inner_right)
    bend_output_ref = c.add_ref(bend_output_right)

    output = gf.get_component(bend_output, angle=angle_outer, cross_section=xo)
    if not np.allclose(output["o1"].center, (0, 0)) or output["o1"].angle != 180:
        raise ValueError("bend_output must start at (0, 0) facing west")
    # Circular buses keep their analytic arc endpoint to avoid rounding twice;
    # other bends end where they were built.
    origin = bend_output_ref["o2"].center
    if not follows_inner:
        arc_end = geometry.arc(radius + spacing, angle_outer)[-1]
        if np.allclose(origin, arc_end, rtol=0, atol=2 * c.kcl.dbu):
            origin = arc_end
    output_ref = c.add_ref_off_grid(
        output, origin[0], origin[1], angle=angle_outer, reflection=True
    )
    # gdsfactory `connect`s the output bend, which records the net; record it
    # here without moving the off-grid reference.
    c.record_route_connect(output_ref["o1"], bend_output_ref["o2"])

    bend_inner_ref.movey(bend_inner_ref["o1"].center[1] + spacing)

    c.add_port("o1", port=bend_output_ref["o1"])
    c.add_port("o2", port=bend_inner_ref["o1"])
    c.add_port("o3", port=output_ref["o2"])
    c.add_port("o4", port=bend_inner_ref["o2"])
    return c


def coupler_ring_bend(
    radius: float | None = 0.0,
    coupler_gap: float = 0.2,
    coupling_angle_coverage: float = 90.0,
    length_x: float = 0.0,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_circular_all_angle",
    bend_output: gt.ComponentSpecOrComponent = "bend_euler",
    straight: gt.ComponentSpecOrComponent = "straight",
    *,
    coupler_bend: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Two back-to-back coupler_bend.

    Args:
        radius: um. Default is None, which uses the default radius of the cross_section.
        coupler_gap: um.
        coupling_angle_coverage: degrees.
        length_x: horizontal straight length.
        cross_section_inner: spec inner bend.
        cross_section_outer: spec outer bend.
        bend: for bend.
        bend_output: for bend.
        straight: for straight.

    Notes:
        Two `coupler_bend`s back to back, joined by inner and outer straights
        of `length_x`. Ports `o1`/`o2` at the left, `o4`/`o3` at the right.
    """
    cross_section_inner = gf.get_cross_section(cross_section_inner)
    cross_section_outer = gf.get_cross_section(cross_section_outer)
    c = gf.Component("coupler_ring_bend")
    cp = gf.get_cell(coupler_bend)(
        radius=radius,
        coupler_gap=coupler_gap,
        coupling_angle_coverage=coupling_angle_coverage,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
        bend=bend,
        bend_output=bend_output,
    )
    inner = gf.get_component(
        straight, length=length_x, cross_section=cross_section_inner
    )
    outer = gf.get_component(
        straight, length=length_x, cross_section=cross_section_outer
    )

    coupler_right = c << cp
    coupler_left = c << cp
    straight_inner = (c << inner).movex(-length_x / 2)
    straight_outer = (c << outer).movex(-length_x / 2)

    coupler_left.connect("o1", straight_outer["o1"])
    straight_inner.connect("o1", coupler_left["o2"])
    coupler_right.connect("o2", straight_inner["o2"], mirror=True)
    straight_outer.connect("o2", coupler_right["o1"])

    c.add_port("o1", port=coupler_left["o3"])
    c.add_port("o2", port=coupler_left["o4"])
    c.add_port("o4", port=coupler_right["o3"])
    c.add_port("o3", port=coupler_right["o4"])
    return c


def ring_single_bend_coupler(
    radius: float = 5.0,
    gap: float = 0.2,
    coupling_angle_coverage: float = 180.0,
    bend_all_angle: str = "bend_circular_all_angle",
    bend: gt.ComponentSpecOrComponent = "bend_circular",
    bend_output: gt.ComponentSpecOrComponent = "bend_euler",
    length_x: float = 0.6,
    length_y: float = 0.6,
    cross_section_inner: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_outer: gf.cross_section.CrossSectionSpec = "strip",
    *,
    coupler_ring_bend: gt.ComponentSpecOrComponent,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns ring with curved coupler.

    TODO: enable euler bends.

    Args:
        radius: um.
        gap: um.
        coupling_angle_coverage: degrees.
        bend_all_angle: for bend.
        bend: for bend.
        bend_output: for bend.
        length_x: horizontal straight length.
        length_y: vertical straight length.
        cross_section_inner: spec inner bend.
        cross_section_outer: spec outer bend.

    Notes:
        A ring with a curved coupler: a `coupler_ring_bend` closed by straights
        and bends. Ports `o1` and `o2` on the bus (the coupler's outer ports).
    """
    cross_section_inner = gf.get_cross_section(cross_section_inner)
    cross_section_outer = gf.get_cross_section(cross_section_outer)
    c = gf.Component("ring_single_bend_coupler")
    coupler = gf.get_cell(coupler_ring_bend)(
        radius=radius,
        coupler_gap=gap,
        coupling_angle_coverage=coupling_angle_coverage,
        length_x=length_x,
        cross_section_inner=cross_section_inner,
        cross_section_outer=cross_section_outer,
        bend=bend_all_angle,
        bend_output=bend_output,
    )
    cb = c << coupler
    cross_section = cross_section_inner
    sx = gf.get_cell(straight)(length=length_x, cross_section=cross_section)
    sy = gf.get_cell(straight)(length=length_y, cross_section=cross_section)
    b = gf.get_component(bend, cross_section=cross_section, radius=radius)
    sl = c << sy
    sr = c << sy
    bl = c << b
    br = c << b
    st = c << sx

    sl.connect("o1", cb["o2"])
    bl.connect("o2", sl["o2"], mirror=True)
    st.connect("o2", bl["o1"])
    sr.connect("o1", br["o1"])
    sr.connect("o2", cb["o3"])
    br.connect("o2", st["o1"], mirror=True)

    c.add_port("o2", port=cb["o4"])
    c.add_port("o1", port=cb["o1"])
    c.flatten()
    return c
