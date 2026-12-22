"""spirals.spiral_double: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry

__all__ = ["spiral_double"]


def _arm_size(
    bend: gf.Component, xs: gf.CrossSection, pitch: float
) -> tuple[float, float]:
    """Return the port span and straight run needed to clear both U-bends."""
    # Express the U in the frame of its ports. A Hermite U, for instance,
    # starts at (radius, 0) facing south instead of at the origin facing west.
    start, end = bend["o1"], bend["o2"]
    delta = np.subtract(end.center, start.center)
    span = float(np.linalg.norm(delta))
    if not span or xs.layer is None:
        raise ValueError("spiral_double requires a bend span and core layer")
    normal = delta / span
    tangent = np.array([normal[1], -normal[0]])
    for port in (start, end):
        angle = np.radians(port.angle)
        if not np.allclose(tangent, [-np.cos(angle), -np.sin(angle)]):
            raise ValueError(
                "spiral_double needs a 180 degree bend with parallel ports"
            )

    polygons = bend.get_polygons(layer=xs.layer)
    if not polygons:
        raise ValueError("inner bend draws no geometry on the spiral core layer")
    points = np.concatenate(polygons) - start.center
    x = points @ tangent
    # The first semicircle runs from y=span to y=-span-pitch. Its centre
    # is at (run, -pitch/2). Leave pitch minus half a core between this
    # centre line and the drawn edge. At each vertex solve the circle
    # equation for the shortest horizontal run that clears it.
    limit = span - pitch / 2 + xs.width / 2
    y = points @ normal
    # Both arms use the same run. In one arm's frame the two possible
    # heights of a bend vertex are -y and y-span.
    height = np.maximum(np.abs(pitch / 2 - y), np.abs(pitch / 2 + y - span))
    if height.max() > limit + bend.kcl.dbu:
        raise ValueError("the inner bend does not fit between the spiral arms")
    run = x - np.sqrt(np.maximum(0, limit**2 - height**2))
    return span, max(0.0, float(run.max()))


def _winding(
    span: float,
    run: float,
    pitch: float,
    loops: float,
    npoints: int,
) -> np.ndarray:
    """Interleave parallel half-turns around the centre bends."""
    if loops <= 0 or npoints < 2:
        raise ValueError("a spiral needs positive loops and at least two points")
    halves = 2 * loops
    full = int(halves)
    tail = (halves - full) * np.pi
    count = max(3, int(np.ceil((npoints - 1) / max(1, halves))))
    angles = np.linspace(0, np.pi, count + 1)
    if tail:
        # Include the final tangent on every turn, including partial turns.
        nearest = int(round(count * tail / np.pi))
        if 0 < nearest < count:
            angles[nearest] = tail
        else:
            angles = np.sort(np.append(angles, tail))

    # Circumscribe every arc with the same tangents. Sampling points on
    # the circle instead would lose spacing along the chords between them.
    step = np.diff(angles) / 2
    mid = angles[:-1] + step
    outward = np.column_stack((np.sin(mid), np.cos(mid))) / np.cos(step)[:, None]
    centre = np.array([run, -pitch / 2])
    radius = span + pitch / 2
    parts = [np.array([[0.0, span]])]
    for turn in range(full):
        parts.append((-1) ** turn * (centre + (radius + turn * pitch) * outward))
    if tail:
        stop = int(np.searchsorted(angles, tail))
        last = np.vstack((outward[:stop], [np.sin(tail), np.cos(tail)]))
        parts.append((-1) ** full * (centre + (radius + full * pitch) * last))
    else:
        parts.append(np.array([[0.0, (-1) ** full * (span + full * pitch)]]))
    return np.vstack(parts)


def _spiral_archimedean(
    min_bend_radius: float = 10.0,
    separation: float = 2.0,
    number_of_loops: float = 3.0,
    npoints: int = 1000,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """The `spiral_archimedean` centre line, swept."""
    cross_section = gf.get_cross_section(cross_section)
    theta = np.linspace(0, number_of_loops * 2 * np.pi, int(npoints))
    radius = separation / np.pi * theta + min_bend_radius
    points = [
        (float(r * np.sin(t)), float(r * np.cos(t))) for r, t in zip(radius, theta)
    ]
    c = gf.Component("_spiral_archimedean")
    geometry.sweep(c, points, cross_section, 0, 0)
    return c


def _spiral_double_arm(
    span: float = 10.0,
    straight_length: float = 0.0,
    separation: float = 2.0,
    number_of_loops: float = 3.0,
    npoints: int = 1000,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Sweep one interleaved arm of `spiral_double` around the central bends."""
    cross_section = gf.get_cross_section(cross_section)
    path = _winding(span, straight_length, separation, number_of_loops, npoints)
    c = gf.Component("_spiral_double_arm")
    # sweep walks the points in Python. Convert the array once instead
    # of unpacking NumPy scalars in every offset calculation.
    geometry.sweep(c, path.tolist(), cross_section, 0, -360 * number_of_loops)
    return c


def spiral_double(
    min_bend_radius: float = 10.0,
    separation: float = 2.0,
    number_of_loops: float = 3.0,
    npoints: int = 1000,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_circular",
    *,
    _spiral_double_arm: gt.ComponentSpecOrComponent = _spiral_double_arm,
) -> gf.Component:
    """Returns a spiral double (spiral in, and then out).

    Args:
        min_bend_radius: inner radius of the spiral.
        separation: minimum centre-to-centre distance between adjacent arms in um.
        number_of_loops: number of loops per spiral.
        npoints: target number of points along each arm.
        cross_section: cross-section to extrude the structure with.
        bend: factory for the bends in the middle of the double spiral.

    Notes:
        Two interleaved spirals joined by two 180-degree bends. Each
        semicircular turn starts with enough straight waveguide to clear
        the middle bends. The result is flat.
    """
    cross_section = gf.get_cross_section(cross_section)
    if separation <= cross_section.width:
        raise ValueError("spiral separation must exceed the core width")
    c = gf.Component("spiral_double")
    bend_component = gf.get_component(
        bend, radius=min_bend_radius / 2, angle=180.0, cross_section=cross_section
    )
    bend1 = c << bend_component
    bend2 = (c << bend_component).connect("o2", bend1["o1"], mirror=True)
    # The arm depends on just the span and run, so it can be shared between bends.
    span, run = _arm_size(bend_component, cross_section, separation)
    arm_factory = (
        gf.get_cell(_spiral_double_arm)
        if isinstance(_spiral_double_arm, str)
        else _spiral_double_arm
    )
    spiral = arm_factory(
        span=span,
        straight_length=run,
        separation=separation,
        number_of_loops=number_of_loops,
        npoints=npoints,
        cross_section=cross_section,
    )
    spiral1 = c << spiral
    spiral2 = (c << spiral).mirror()
    spiral2.connect("o1", bend2["o1"])
    spiral1.connect("o1", bend1["o2"], mirror=True)
    c.add_port("o1", port=spiral1["o2"])
    c.add_port("o2", port=spiral2["o2"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
