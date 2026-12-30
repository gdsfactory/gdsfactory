"""gdsfactory10's mirror of gdsfactory9's ``path.py``."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Literal, Protocol, TypeVar, cast

import numpy as np
import numpy.typing as npt

from gdsfactory import _gdsf, kdb
from gdsfactory._gdsf import extrude as _extrude
from gdsfactory._kcl import kcl
from gdsfactory._migration import (
    MirrorAdded,
    MirrorAlternative,
    MirrorRemoved,
    MirrorTypeDivergence,
    mirrors,
)
from gdsfactory.functions import path_length

if TYPE_CHECKING:
    from typing import Sequence

    from numpy.typing import NDArray

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.cross_section.base import Transition, TransitionAsymmetric
    from gdsfactory.typings import (
        ComponentSpec,
        CrossSectionSpec,
        LayerSpec,
        WidthTypes,
    )


__all__ = [
    "DEFAULT_BEND_POINTS_DISTANCE",
    "MAX_DEGREES_PER_BEND_POINT",
    "Path",
    "PathFactory",
    "T",
    "adiabatic_polyfit_TE1550SOI_220nm",
    "along_path",
    "arc",
    "euler",
    "extrude",
    "extrude_transition",
    "reflect_points",
    "smooth",
    "spiral_archimedean",
    "straight",
    "topic",
    "transition",
    "transition_adiabatic",
    "transition_asymmetric",
    "transition_exponential",
]

# gdsfactory9 reads this from the active PDK; gdsfactory10 has no PDK, so it uses the
# generic PDK's default (`bend_points_distance = 20 nm`).
DEFAULT_BEND_POINTS_DISTANCE = 0.02
MAX_DEGREES_PER_BEND_POINT = 5.0


def _bend_npoints_floor(angle: float) -> int:
    """gdsfactory9's minimum auto-computed bend points: a curve, not a chord."""
    return math.ceil(abs(angle) / MAX_DEGREES_PER_BEND_POINT) + 1


class _Displacement(Protocol):
    @property
    def x(self) -> float: ...
    @property
    def y(self) -> float: ...


class _Transform(Protocol):
    @property
    def angle(self) -> float: ...
    @property
    def disp(self) -> _Displacement: ...


class Path:
    """A polyline, gdsfactory10's stand-in for gdsfactory9's ``Path``.

    gdsfactory9's `Path` is a kfactory `UMGeometricObject`; gdsfactory10 keeps the
    points and the start/end angles, and `straight`/`arc` build it.
    """

    def __init__(
        self,
        points: Sequence[tuple[float, float]] | np.ndarray | Path | None = None,
        start_angle: float | None = None,
        end_angle: float | None = None,
    ) -> None:
        if isinstance(points, Path):
            points = points.points
        if points is None:
            points = [(0.0, 0.0)]
        points = np.asarray(kdb._points_um(points), dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("a path is a sequence of (x, y) points")
        self.points = points
        self.start_angle = 0.0
        self.end_angle = 0.0
        if len(points) >= 2:
            first = points[1] - points[0]
            last = points[-1] - points[-2]
            self.start_angle = math.degrees(math.atan2(first[1], first[0]))
            self.end_angle = math.degrees(math.atan2(last[1], last[0]))
        if start_angle is not None:
            self.start_angle = start_angle
        if end_angle is not None:
            self.end_angle = end_angle
        self.info = {}

    def append(self, points: Sequence[tuple[float, float]] | np.ndarray | Path) -> None:
        """Append `points`; a `Path` connects at this path's end, rotated so it
        continues smoothly, and a list of paths appends each in turn
        (gdsfactory9's `Path.append`)."""
        if isinstance(points, list) and any(
            isinstance(item, (Path, list)) for item in points
        ):
            for item in points:
                self.append(item)
            return
        if isinstance(points, Path):
            start_angle, end_angle = points.start_angle, points.end_angle
            pts = points.points
        else:
            pts = np.asarray(kdb._points_um(points), dtype=np.float64)
            start_angle = end_angle = 0.0
            if len(pts) > 1:
                start_angle = math.degrees(math.atan2(*(pts[1] - pts[0])[::-1]))
                end_angle = math.degrees(math.atan2(*(pts[-1] - pts[-2])[::-1]))
        if not len(pts):
            return
        from gdsfactory.component_layout import rotate_points

        angle = self.end_angle - start_angle
        pts = np.asarray(rotate_points(pts, angle), dtype=np.float64)
        pts = pts + (self.points[-1] - pts[0])
        self.end_angle = (end_angle + angle) % 360
        self.points = np.vstack([self.points, pts[1:]])

    def length(self) -> float:
        # gdsfactory rounds the polyline length to 3 decimals
        # (`gdsfactory/path.py` `Path.length`).
        return round(path_length(self.points), 3)

    def copy(self) -> Path:
        copy = Path(self.points.copy())
        copy.start_angle = self.start_angle
        copy.end_angle = self.end_angle
        copy.info = dict(self.info)
        return copy

    def invert(self) -> Path:
        """Reverse the path in place, as gdsfactory9's `Path.invert`: the shape
        is unchanged, its start becomes its end."""
        self.points = self.points[::-1]
        self.start_angle, self.end_angle = (
            (self.end_angle + 180) % 360,
            (self.start_angle + 180) % 360,
        )
        return self

    def mirror(
        self, p1: tuple[float, float] = (0, 1), p2: tuple[float, float] = (0, 0)
    ) -> Path:
        """Reflect the path across `p1`-`p2`, by default the y axis, as gdsfactory9's."""
        self.points = reflect_points(self.points, p1, p2)
        line_angle = float(np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0])))
        self.start_angle = (2 * line_angle - self.start_angle) % 360
        self.end_angle = (2 * line_angle - self.end_angle) % 360
        return self

    def rotate(self, angle: float = 45) -> Path:
        """Rotate the path in place, as gdsfactory9's."""
        from gdsfactory.component_layout import rotate_points

        self.points = rotate_points(self.points, angle)
        self.start_angle = (self.start_angle + angle) % 360
        self.end_angle = (self.end_angle + angle) % 360
        return self

    def move(
        self,
        origin: tuple[float, float] = (0, 0),
        destination: tuple[float, float] | None = None,
    ) -> Path:
        """Translate the path in place, as gdsfactory9's."""
        if destination is None:
            destination = origin
            origin = (0, 0)
        delta = np.asarray(kdb._point_um(destination), dtype=np.float64) - np.asarray(
            kdb._point_um(origin), dtype=np.float64
        )
        self.points = self.points + delta
        return self

    def mirror_y(self, y0: float = 0) -> Path:
        """Reflect across the horizontal line y=`y0`, as gdsfactory9's."""
        self.points = np.asarray(self.points, dtype=np.float64).copy()
        self.points[:, 1] = 2 * y0 - self.points[:, 1]
        self.start_angle = (-self.start_angle) % 360
        self.end_angle = (-self.end_angle) % 360
        return self

    def mirror_x(self, x0: float = 0) -> Path:
        """Reflect across the vertical line x=`x0`, as gdsfactory9's."""
        self.points = np.asarray(self.points, dtype=np.float64).copy()
        self.points[:, 0] = 2 * x0 - self.points[:, 0]
        self.start_angle = (180 - self.start_angle) % 360
        self.end_angle = (180 - self.end_angle) % 360
        return self

    def drotate(self, angle: float = 45) -> Path:
        """Rotate about the path's first point, as gdsfactory9's `drotate`."""
        if not len(self.points):
            return self
        origin = self.points[0].copy()
        self.move(origin, (0, 0))
        self.rotate(angle)
        self.move((0, 0), origin)
        return self

    def transform(self, trans: _Transform) -> Path:
        """Apply a KLayout transform in place, as gdsfactory9's `Path.transform`.

        KLayout applies magnification, then mirroring at the x-axis, then
        rotation, then displacement. `trans` is duck-typed: an integer
        transform is in database units.
        """
        points = np.asarray(self.points, dtype=np.float64)
        mag = float(getattr(trans, "mag", 1.0))
        angle = float(trans.angle)
        # Simple KLayout transforms expose a rotation code. Complex transforms
        # and native instance.dtrans already store degrees.
        simple = hasattr(trans, "rot") and not hasattr(trans, "mag")
        if simple:
            angle *= 90
        mirror = (
            bool(trans.is_mirror())
            if hasattr(trans, "is_mirror") and callable(trans.is_mirror)
            else bool(getattr(trans, "mirror", False))
        )
        disp = trans.disp if hasattr(trans, "disp") else trans
        x, y = float(disp.x), float(disp.y)
        if isinstance(disp.x, int):
            x, y = kcl.to_um(x), kcl.to_um(y)
        points = points * mag
        if mirror:
            points[:, 1] = -points[:, 1]
        if simple:
            # No trigonometric residue on a cardinal transform.
            cos, sin = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(trans.angle) % 4]
        else:
            rad = math.radians(angle)
            cos, sin = math.cos(rad), math.sin(rad)
        points = np.column_stack(
            (
                points[:, 0] * cos - points[:, 1] * sin,
                points[:, 0] * sin + points[:, 1] * cos,
            )
        )
        self.points = points + (x, y)
        if mirror:
            self.start_angle = angle - self.start_angle
            self.end_angle = angle - self.end_angle
        else:
            self.start_angle = self.start_angle + angle
            self.end_angle = self.end_angle + angle
        self.start_angle %= 360
        self.end_angle %= 360
        return self

    def __add__(self, other: Path) -> Path:
        """This path with `other` connected at its end."""
        result = self.copy()
        result.append(other)
        return result

    def __iadd__(self, other: Path) -> Path:
        """`path += other`: connect `other` at this path's end, in place
        (gdsfactory9's `Path.__iadd__`)."""
        self.append(other)
        return self

    def extrude(
        self,
        cross_section: gt.CrossSectionSpec | None = None,
        simplify: float | dict[int, float] | None = None,
        ports: dict[int, tuple[str, str] | tuple[str, str, str]] | None = None,
        width: float | None = None,
        all_angle: bool = False,
        add_bbox: bool = False,
        width_function: Callable[[float], float]
        | dict[int, Callable[[float], float]]
        | None = None,
        offset_function: Callable[[float], float] | None = None,
        insets: dict[int, tuple[float, float]] | None = None,
        hidden: bool | Sequence[int] = False,
    ) -> _gdsf.Component:
        """Extrude this path into a component, as gdsfactory9's `Path.extrude`."""
        return extrude(
            self,
            cross_section,
            simplify=simplify,
            ports=ports,
            width=width,
            all_angle=all_angle,
            add_bbox=add_bbox,
            width_function=width_function,
            offset_function=offset_function,
            insets=insets,
            hidden=hidden,
        )

    def extrude_transition(
        self,
        transition: gf.cross_section.Transition | gf.cross_section.TransitionAsymmetric,
        all_angle: bool = False,
        *,
        ports: dict[int, tuple[str, str, str]] | None = None,
        section_pairs: Sequence[tuple[int | None, int | None]] | None = None,
        skip_transition: Sequence[int] = (),
        hidden: Sequence[int] = (),
        simplify: float | dict[int, float] | None = None,
    ) -> _gdsf.Component:
        """Extrude between two profiles, as gdsfactory9's
        `Path.extrude_transition`."""
        return extrude_transition(
            self,
            transition,
            all_angle=all_angle,
            ports=ports,
            section_pairs=section_pairs,
            skip_transition=skip_transition,
            hidden=hidden,
            simplify=simplify,
        )

    def hash_geometry(self, precision: float = 1e-4) -> int:
        """A stable hash of the path's geometry, as gdsfactory9's
        `Path.hash_geometry`."""
        import hashlib

        rounded = np.round(self.points / precision).astype(np.int64)
        return int.from_bytes(
            hashlib.blake2b(rounded.tobytes(), digest_size=8).digest(), "little"
        )

    def __eq__(self, other: object) -> bool:
        """Compare the exact points and endpoint angles, as in gdsfactory9."""
        return (
            isinstance(other, Path)
            and np.array_equal(self.points, other.points)
            and self.start_angle == other.start_angle
            and self.end_angle == other.end_angle
        )

    def __hash__(self) -> int:
        """gdsfactory9's `Path.__hash__`: the geometry's hash."""
        return self.hash_geometry()

    def bbox_np(self) -> np.ndarray:
        """The bounds as `[[xmin, ymin], [xmax, ymax]]`, as gdsfactory9's."""
        if not len(self.points):
            return np.zeros((2, 2))
        return np.array([self.points.min(axis=0), self.points.max(axis=0)])

    def centerpoint_offset_curve(
        self,
        points: npt.ArrayLike,
        offset_distance: npt.ArrayLike,
        start_angle: float | None = None,
        end_angle: float | None = None,
    ) -> np.ndarray:
        """`points` offset to the right of travel by `offset_distance` (one
        value, or one per point), as gdsfactory9's `centerpoint_offset_curve`.

        Each vertex is mitered, so the segments stay parallel. The two ends
        move square to `start_angle` / `end_angle` in degrees, or to the end
        segments when None."""
        from gdsfactory.component_functions import _geometry

        points = np.asarray(points, dtype=np.float64)
        count = len(points)
        if count == 0:
            return points.copy()
        offsets = np.asarray(offset_distance, dtype=np.float64)
        if offsets.size == 1:
            # A one-element list or array broadcasts over the whole path, as
            # gdsfactory's does.
            offsets = np.full(count, offsets.item())

        # A repeated point (a joined path's can differ by a rounding error) has
        # no heading of its own: it shares the miter of the vertex it repeats.
        distinct = np.ones(count, dtype=bool)
        steps = np.abs(np.diff(points, axis=0))
        distinct[1:] = np.any(steps > _geometry._DISTINCT_TOLERANCE, axis=1)
        vertices = points[distinct]
        if len(vertices) > 1:
            cos_mid, sin_mid, sin_half = _geometry._offset_axes_array(vertices)
            # A 180-degree turn has no finite miter: leave its vertex in place.
            scale = np.zeros_like(sin_half)
            np.divide(1.0, sin_half, out=scale, where=np.abs(sin_half) > 1e-9)
            normals = -np.column_stack((cos_mid, sin_mid)) * scale[:, None]
        else:
            normals = np.array([[0.0, -1.0]])
        normals = normals[np.cumsum(distinct) - 1]
        for index, angle in ((0, start_angle), (-1, end_angle)):
            if angle is not None:
                radians = math.radians(angle)
                normals[index] = math.sin(radians), -math.cos(radians)
        return points + normals * offsets[:, None]

    def offset(self, offset: float | Callable[..., npt.ArrayLike] = 0) -> Path:
        """Offset the path to the right of travel, in place. `offset` is a
        distance, or a callable `f(t)` with `t` the fraction of the path's
        length from 0 to 1, as gdsfactory9's. A callable also turns the end
        angles by its slope at each end."""
        start_angle, end_angle = self.start_angle, self.end_angle
        distance: npt.ArrayLike
        if callable(offset):
            function = cast("Callable[..., npt.ArrayLike]", offset)
            steps = np.hypot(*np.diff(self.points, axis=0).T)
            lengths = np.concatenate([[0.0], np.cumsum(steps)])
            length = lengths[-1]
            if length > 0:
                distance = function(lengths / length)
                step = 1e-6
                rise_start = np.subtract(function(step), function(0.0)).item()
                rise_end = np.subtract(function(1.0), function(1.0 - step)).item()
                run = step * length
                start_angle -= math.degrees(math.atan2(rise_start, run))
                end_angle -= math.degrees(math.atan2(rise_end, run))
                start_angle %= 360
                end_angle %= 360
            else:
                distance = function(lengths)
        else:
            distance = offset
        self.points = self.centerpoint_offset_curve(
            self.points, distance, self.start_angle, self.end_angle
        )
        self.start_angle, self.end_angle = start_angle, end_angle
        return self

    def plot(self) -> None:
        """Plot the path's points in matplotlib, as gdsfactory9's.

        Imports matplotlib only when called (it is never a gdsfactory10
        dependency); the docs runtime loads it on demand.

        Example:
            ```gdsf
            import gdsfactory as gf

            p = gf.path.topic(radius=10, angle=90, p=0.1)
            p.plot()
            ```
        """
        import matplotlib.pyplot as plt  # ty: ignore[import-not-found] - optional, not a dependency

        plt.plot(self.points[:, 0], self.points[:, 1])
        plt.axis("equal")
        plt.grid(True)
        plt.show()

    def __len__(self) -> int:
        return len(self.points)

    def __repr__(self) -> str:
        return f"Path({len(self.points)} points)"


PathFactory = Callable[..., Path]
"""A callable that builds a `Path`."""

T = TypeVar("T", float, npt.NDArray[np.float64])
"""A float or an array of floats, as gdsfactory's `T`."""


adiabatic_polyfit_TE1550SOI_220nm = np.array(
    [
        1.02478963e-09,
        -8.65556534e-08,
        3.32415694e-06,
        -7.68408985e-05,
        1.19282177e-03,
        -1.31366332e-02,
        1.05721429e-01,
        -6.31057637e-01,
        2.80689677e00,
        -9.26867694e00,
        2.24535191e01,
        -3.90664800e01,
        4.71899278e01,
        -3.74726005e01,
        1.77381560e01,
        -1.12666286e00,
    ]
)


@mirrors(
    "gdsfactory.path.extrude",
    removed={
        "all_angle": "gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return",
        "register_cross_section": "a no-op in gdsfactory 9.51 too (its extrude never reads it); gdsfactory10 ports carry their own profile, so there is nothing to register",
    },
    alternative={
        "layer": "cross_section",
        "width": "cross_section",
    },
    type_divergence={
        "return": "gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle)",
    },
    adds=("add_bbox", "hidden", "insets", "offset_function", "ports", "width_function"),
)
def extrude(
    p: Path,
    cross_section: CrossSectionSpec | None = None,
    width: Annotated[float | None, MirrorAlternative("cross_section")] = None,
    simplify: float | None = None,
    ports: dict[int, tuple[str, str] | tuple[str, str, str]] | None = None,
    all_angle: Annotated[
        bool,
        MirrorRemoved(
            "gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return"
        ),
    ] = False,
    register_cross_section: Annotated[
        bool,
        MirrorRemoved(
            "a no-op in gdsfactory 9.51 too (its extrude never reads it); gdsfactory10 ports carry their own profile, so there is nothing to register"
        ),
    ] = False,
    add_bbox: Annotated[bool, MirrorAdded] = False,
    width_function: Annotated[
        Callable[[float], float] | dict[int, Callable[[float], float]] | None,
        MirrorAdded,
    ] = None,
    offset_function: Annotated[Callable[[float], float] | None, MirrorAdded] = None,
    insets: Annotated[dict[int, tuple[float, float]] | None, MirrorAdded] = None,
    hidden: Annotated[bool | Sequence[int], MirrorAdded] = False,
) -> Annotated[
    Component,
    MirrorTypeDivergence(
        "gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle)"
    ),
]:
    """Extrude a `Path` into a component, as gdsfactory9's ``path.extrude``.

    Re-modeled over gdsfactory10's Rust ``extrude``; `all_angle`, `add_bbox`,
    `width_function`, `offset_function` and `hidden` are accepted for
    compatibility but not honored. An **inset** moves a port that far along the
    path, so its tangent is the one there.

    Args:
        p: a path is a list of points (arc, straight, euler).
        cross_section: to extrude.
        width: [alternative -> cross_section] optional width to extrude.
        simplify: Tolerance value for the simplification algorithm. All points that can be removed without changing the resulting polygon by more than the value listed here will be removed.
        ports: Ports to process.
        all_angle: [removed: gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return] if True, returns a ComponentAllAngle.
        register_cross_section: [removed: a no-op in gdsfactory 9.51 too (its extrude never reads it); gdsfactory10 ports carry their own profile, so there is nothing to register] if True, registers the cross-section factory used for extrusion in the global cross-section registry.
        add_bbox: [review -> removed: gdsfactory10 extrude builds exact band polygons; bbox layers belong to cross-section bbox_layers] Add bbox.
        width_function: [review -> removed: dynamic section widths are owned by a materializer in gdsfactory10] Width function.
        offset_function: [review -> removed: dynamic section offsets are owned by a materializer in gdsfactory10] Offset function.
        insets: [review -> keep: gdsfactory10 honors insets on extrude to shift ports along the path] Insets.
        hidden: [review -> removed: gdsfactory10 Section.hidden has no equivalent and is ignored] Hidden.

    gdsfactory9 Args:
        layer: [alternative -> cross_section] Use `cross_section` instead (optional layer to extrude.).

    Returns:
        [type_divergence: gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle)] Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf

        p = gf.path.euler(radius=10, angle=90)
        gf.path.extrude(p, cross_section=gf.cross_section.strip()).plot()
        ```
    """
    from gdsfactory import Component
    from gdsfactory.pdk import get_cross_section

    if cross_section is None:
        raise ValueError("extrude requires a cross_section")
    cross_section = get_cross_section(cross_section)
    if width is not None:
        from gdsfactory.cross_section import with_width

        cross_section = with_width(cross_section, width)
    component = Component()
    primary = cross_section.core_bands[0]
    start_end = ("o1", "o2")
    extra_ports = None
    port_types = {}
    if isinstance(ports, dict):
        start_end = None
        extra_ports = {}
        for band, names in ports.items():
            start, end = names[0], names[1]
            if len(names) > 2 and names[2]:
                port_types[start] = names[2]
                port_types[end] = names[2]
            if band == primary:
                start_end = (start, end)
            else:
                extra_ports[band] = (start, end)
    elif ports is not None:
        start_end = (ports[0], ports[1])
        if len(ports) > 2 and ports[2]:
            port_types[start_end[0]] = ports[2]
            port_types[start_end[1]] = ports[2]
    if simplify is not None and not isinstance(simplify, dict):
        if isinstance(simplify, (list, tuple)):
            simplify = {index: tolerance for index, tolerance in enumerate(simplify)}
        else:
            # A single tolerance covers every band, as gdsfactory's.
            simplify = {
                index: float(simplify) for index in range(len(cross_section.bands()))
            }
    # The native sweep derives the port faces from the same edge samples.
    band_offsets = None
    if width_function or offset_function:
        import numpy as np

        sections = cross_section.get_sections()
        # Sampling density is not progress along the extrusion. In particular,
        # bends and adjacent straights can have very different point spacing.
        lengths = np.linalg.norm(np.diff(p.points, axis=0), axis=1)
        ts = np.concatenate(([0.0], np.cumsum(lengths)))
        if ts[-1]:
            ts /= ts[-1]
        edges = []
        sampled = set()
        for index, (layer, low, high) in enumerate(sections):
            # gdsfactory takes either a callable for the **core** band or a
            # `{band: callable}` mapping.
            if isinstance(width_function, dict):
                width_at = width_function.get(index)
            else:
                width_at = width_function if index == primary else None
            widths = (
                np.asarray([_gdsf._snap_width(width_at(float(t))) for t in ts])
                if width_at
                else np.full(len(ts), high - low)
            )
            # A width request replaces the old span about a grid centre.
            # An offset alone translates both stored edges by the same steps.
            mid = (low + high) / 2.0
            if width_at:
                dbu = _gdsf.dbu()
                mid = ((round(low / dbu) + round(high / dbu)) // 2) * dbu
            centre = np.full(len(ts), mid)
            # gdsfactory offsets the **core**; a cladding keeps its own centre.
            if width_at:
                sampled.add(index)
            if offset_function and index == primary:
                sampled.add(index)
                centre += np.asarray(
                    [_gdsf.snap(offset_function(float(t))) for t in ts]
                )
            edges.append((index, centre - widths / 2.0, centre + widths / 2.0))
        band_offsets = {
            index: ([float(v) for v in near], [float(v) for v in far])
            for index, near, far in edges
            # Keep constant bands eligible for their own inset spine.
            if index in sampled
        }
        if np.linalg.norm(p.points[0] - p.points[-1]) <= 1e-6 * _gdsf.dbu():
            for near, far in band_offsets.values():
                if not np.isclose(
                    near[0], near[-1], rtol=0, atol=1e-9
                ) or not np.isclose(far[0], far[-1], rtol=0, atol=1e-9):
                    raise ValueError(
                        "closed paths need periodic width_function and offset_function"
                    )
    _extrude(
        component,
        cross_section,
        p.points,
        ports=start_end,
        extra_ports=extra_ports,
        simplify=simplify,
        insets=insets,
        angles=(p.start_angle, p.end_angle),
        band_offsets=band_offsets,
        port_types=port_types or None,
    )
    return component


@mirrors("gdsfactory.path.along_path")
def along_path(
    p: Path,
    component: ComponentSpec,
    spacing: float,
    padding: float,
) -> Component:
    """A component with copies of `component` along the path `p`, as gdsfactory9's.

    Args:
        p: Path to place components along.
        component: Component to repeat along the path. The unrotated version of this object should be oriented for placement on a horizontal line.
        spacing: distance between component placements.
        padding: minimum distance from the path start to the first component.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf

        p = gf.path.straight(length=20)
        gf.path.along_path(p, gf.components.rectangle(size=(1, 1)), spacing=4, padding=2).plot()
        ```
    """
    from gdsfactory import Component
    from gdsfactory._resolve import get_component

    component = (
        component if isinstance(component, Component) else get_component(component)
    )
    length = p.length()
    # 3 // 0.1 is 29: allow for the float error of an exact multiple.
    number = math.floor((length - 2 * padding) / spacing + 1e-9) + 1
    c = Component()
    cum_dist = 0.0
    next_component = (length - (number - 1) * spacing) / 2
    placed = 0
    segment_vectors = np.diff(p.points, axis=0)
    segment_lengths = np.linalg.norm(segment_vectors, axis=1)
    nonzero_indices = np.flatnonzero(segment_lengths > 0)
    if len(nonzero_indices) == 0:
        return c
    last_segment_index = int(nonzero_indices[-1])
    for i, start_pt in enumerate(p.points[:-1]):
        segment_length = float(segment_lengths[i])
        if segment_length == 0.0:
            continue
        segment_vector = segment_vectors[i]
        unit_vector = segment_vector / segment_length
        angle = float(np.rad2deg(np.arctan2(segment_vector[1], segment_vector[0])))
        # `length` is rounded to 1 nm: the last copy can lie past the end.
        segment_end = math.inf if i == last_segment_index else cum_dist + segment_length
        while placed < number and next_component <= segment_end:
            added_dist = next_component - cum_dist
            offset = added_dist * unit_vector
            reference = c << component
            destination = start_pt + offset
            reference.rotate(angle).move((float(destination[0]), float(destination[1])))
            next_component += spacing
            placed += 1
        cum_dist += segment_length
    return c


@mirrors("gdsfactory.path.arc")
def arc(
    radius: float | None = 10.0,
    angle: float = 90,
    npoints: int | None = None,
    start_angle: float = -90,
    angular_step: float | None = None,
) -> Path:
    """A radial arc, as gdsfactory9's ``arc``.

    Re-modeled: the default point count uses a fixed bend resolution, since
    gdsfactory9 reads it from the active PDK.

    Args:
        radius: minimum radius of curvature.
        angle: total angle of the curve.
        npoints: Number of points used per 360 degrees. Defaults to pdk.bend_points_distance.
        start_angle: initial angle of the curve for drawing, default -90 degrees.
        angular_step: If provided, determines the angular step (in degrees) between points. This overrides npoints calculation.

    Returns:
        Constructed path.

    Example:
        ```gdsf
        import gdsfactory as gf

        p = gf.path.arc(radius=10, angle=90)
        p.extrude(gf.cross_section.strip()).plot()
        ```
    """
    if not radius:
        raise ValueError("arc() requires a radius argument")
    if npoints is not None and angular_step is not None:
        raise ValueError("arc() requires either npoints or angular_step, not both.")
    if angular_step is not None:
        npoints = math.ceil(abs(angle / angular_step)) + 1
    elif not npoints:
        if abs(angle) < 1e-9:
            npoints = 2
        else:
            npoints = max(
                int(abs(angle) / 360 * radius / DEFAULT_BEND_POINTS_DISTANCE / 2),
                _bend_npoints_floor(angle),
                2,
            )
    else:
        npoints = max(int(npoints), 2)

    t = np.linspace(
        start_angle * np.pi / 180, (angle + start_angle) * np.pi / 180, npoints
    )
    x = radius * np.cos(t)
    y = radius * (np.sin(t) + 1)
    path = Path()
    path.points = np.array((x, y)).T * np.sign(angle)
    path.start_angle = start_angle + 90
    path.end_angle = start_angle + angle + 90
    return path


def _fresnel_cos_sin(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(C(x), S(x))` Fresnel integrals, as gdsfactory9's (scipy if present)."""
    x = np.asarray(x, dtype=np.float64)
    try:
        from scipy.special import fresnel
    except ImportError:
        pass
    else:
        sin_fresnel, cos_fresnel = fresnel(x)
        return cos_fresnel, sin_fresnel
    top = float(np.max(np.abs(x))) if x.size else 0.0
    if top == 0.0:
        return np.zeros_like(x), np.zeros_like(x)
    grid = np.linspace(0.0, top, max(2000, x.size * 40))
    phase = np.pi * grid**2 / 2
    dc = np.empty_like(grid)
    ds = np.empty_like(grid)
    dc[0] = 0.0
    ds[0] = 0.0
    dc[1:] = np.cumsum((np.cos(phase[:-1]) + np.cos(phase[1:])) / 2 * np.diff(grid))
    ds[1:] = np.cumsum((np.sin(phase[:-1]) + np.sin(phase[1:])) / 2 * np.diff(grid))
    return np.interp(x, grid, dc), np.interp(x, grid, ds)


def _fresnel(R0: float, s: float, num_pts: int) -> np.ndarray:
    """The Fresnel integral, as gdsfactory9's `_fresnel`."""
    t = np.linspace(0, s / float(np.sqrt(2) * R0), num_pts)
    cos_fresnel, sin_fresnel = _fresnel_cos_sin(t * np.sqrt(2 / np.pi))
    return np.array(
        [
            cos_fresnel * np.sqrt(np.pi / 2) * np.sqrt(2) * R0,
            sin_fresnel * np.sqrt(np.pi / 2) * np.sqrt(2) * R0,
        ]
    )


def _fresnel_angular(R0: float, s: float, num_pts: int, n_iter: int = 8) -> np.ndarray:
    """The Fresnel integral with uniform angular sampling, as gdsfactory9's.

    `n_iter` is accepted for compatibility and ignored.
    """
    t_max = s / float(np.sqrt(2) * R0)
    theta_max = t_max**2 / 2
    thetas = np.linspace(0, theta_max, num_pts)
    t = np.sqrt(2 * thetas)
    cos_fresnel, sin_fresnel = _fresnel_cos_sin(t * np.sqrt(2 / np.pi))
    return np.array(
        [
            cos_fresnel * np.sqrt(np.pi / 2) * np.sqrt(2) * R0,
            sin_fresnel * np.sqrt(np.pi / 2) * np.sqrt(2) * R0,
        ]
    )


@mirrors("gdsfactory.path.euler")
def euler(
    radius: float = 10,
    angle: float = 90,
    p: float = 0.5,
    use_eff: bool = False,
    npoints: int | None = None,
    angular_step: float | None = None,
) -> Path:
    """An Euler bend that transitions from straight to curved, as gdsfactory9's.

    Re-modeled: the Fresnel integrals are a numpy trapezoid rule (gdsfactory10 has no
    scipy), and the default point count uses a fixed bend resolution (no PDK).

    Args:
        radius: minimum radius of curvature.
        angle: total angle of the curve.
        p: Proportion of the curve that is an Euler curve.
        use_eff: If False: `radius` is the minimum radius of curvature of the bend. If True: The curve will be scaled such that the endpoints match an arc with parameters `radius` and `angle`.
        npoints: Number of points used per 360 degrees.
        angular_step: If provided, determines the angular step (in degrees) between points. This overrides npoints calculation.

    Returns:
        Constructed path.

    Example:
        ```gdsf
        import gdsfactory as gf

        p = gf.path.euler(radius=10, angle=90, p=0.5)
        p.extrude(gf.cross_section.strip()).plot()
        ```
    """
    from gdsfactory.component_functions._geometry import euler_point_counts
    from gdsfactory.component_layout import rotate_points

    if angular_step is not None and npoints is not None:
        raise ValueError("euler() requires either npoints or angular_step, not both.")
    if not radius:
        raise ValueError("euler() requires a radius argument")
    if (p < 0) or (p > 1):
        raise ValueError(f"euler requires argument `p` be between 0 and 1. Got {p}")
    if p == 0:
        path = arc(radius, angle, npoints=npoints, angular_step=angular_step)
        path.info["Reff"] = radius
        path.info["Rmin"] = radius
        return path

    if angle < 0:
        mirror = True
        angle = np.abs(angle)
    else:
        mirror = False

    R0 = 1
    alpha = np.radians(angle)
    sp = float(R0 * np.sqrt(p * alpha))
    with np.errstate(divide="ignore"):
        Rp = R0 / np.sqrt(p * alpha)

    if angular_step is not None:
        npoints = int(np.ceil(abs(angle / angular_step))) + 1
        euler_angle = p * angle / 2
        arc_angle = (1 - p) * angle / 2
        num_pts_euler = max(2, int(np.ceil(euler_angle / angular_step)))
        num_pts_arc = max(2, int(np.ceil(arc_angle / angular_step)) + 1)
        npoints = 2 * num_pts_euler + num_pts_arc - 2
    else:
        if not npoints:
            if abs(angle) <= 1e-6:
                npoints = 1
            else:
                npoints = max(
                    abs(int(angle / 360 * radius / DEFAULT_BEND_POINTS_DISTANCE / 2)),
                    _bend_npoints_floor(angle),
                    # Two points are a straight line.
                    3,
                )
        else:
            npoints = max(int(npoints), 2)
        num_pts_euler, num_pts_arc = euler_point_counts(p, npoints)

    is_small_angle = abs(angle) <= 1e-6

    if num_pts_euler > 0:
        xbend1, ybend1 = _fresnel(R0, sp, num_pts_euler)
        xp, yp = xbend1[-1], ybend1[-1]
        sinc_quarter = np.sinc(p * alpha / (4 * np.pi))
        dx = xp - sp / 2 * sinc_quarter * np.cos(p * alpha / 4)
        dy = yp - (sp**3 / 8) * sinc_quarter**2
    else:
        xbend1 = ybend1 = np.asarray([], dtype=float)
        dx = 0
        dy = 0

    if not is_small_angle:
        arc_angles = np.linspace(p * alpha / 2, alpha / 2, num_pts_arc)
        xbend2 = Rp * np.sin(arc_angles) + dx
        ybend2 = Rp * (1 - np.cos(arc_angles)) + dy
    else:
        xbend2 = np.zeros(num_pts_arc) + dx
        ybend2 = np.zeros(num_pts_arc) + dy

    x = np.concatenate([xbend1, xbend2[1:]])
    y = np.concatenate([ybend1, ybend2[1:]])
    points1 = np.array([x, y]).T
    points2 = np.flipud(np.array([x, -y]).T)
    points2 = rotate_points(points2, angle - 180)
    points2 += -points2[0, :] + points1[-1, :]
    points = np.concatenate([points1[: -1 if len(points1) > 1 else None], points2])

    start_angle = 180 * (angle < 0)
    end_angle = start_angle + angle
    if is_small_angle:
        Reff = Rmin = np.inf
        scale = 0.0
    else:
        dy_ = np.tan(np.radians(end_angle - 90)) * points[-1][0]
        Reff = points[-1][1] - dy_
        Rmin = Rp
        if np.abs(180 - angle) < 1e-3:
            Reff = points[-1][1] / 2
        scale = radius / Reff if use_eff else radius / Rmin
    points *= scale
    if mirror:
        # A negative angle mirrors the path about the x axis.
        points = np.array([points[:, 0], -points[:, 1]]).T
        end_angle = -end_angle % 360

    path = Path()
    path.points = points
    path.start_angle = start_angle
    path.end_angle = end_angle
    path.info["Reff"] = Reff * scale if not is_small_angle else np.inf
    path.info["Rmin"] = Rmin * scale if not is_small_angle else np.inf
    return path


def _linear_transition(y1: float, y2: float) -> Callable[[np.ndarray], np.ndarray]:
    dy = y2 - y1
    return lambda t: y1 + t * dy


def _sinusoidal_transition(y1: float, y2: float) -> Callable[[np.ndarray], np.ndarray]:
    dy = y2 - y1
    return lambda t: y1 + (1 - np.cos(np.pi * t)) * dy / 2


def _parabolic_transition(y1: float, y2: float) -> Callable[[np.ndarray], np.ndarray]:
    dy = y2 - y1
    return lambda t: y1 + np.sqrt(t) * dy


def _compute_offset_directions(
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(cos_theta_mid, sin_theta_mid, sin_half_dtheta_int)` for offset curves."""
    dx = np.diff(points[:, 0])
    dy = np.diff(points[:, 1])
    theta = np.unwrap(np.arctan2(dy, dx))
    theta = np.concatenate([theta[:1], theta, theta[-1:]])
    theta_mid = (np.pi + theta[1:] + theta[:-1]) / 2
    dtheta_int = np.pi + theta[:-1] - theta[1:]
    return np.cos(theta_mid), np.sin(theta_mid), np.sin(dtheta_int / 2)


def _offset_curve_from_directions(
    points: np.ndarray,
    offset_distance: np.ndarray,
    cos_theta_mid: np.ndarray,
    sin_theta_mid: np.ndarray,
    sin_half: np.ndarray,
    start_angle: float | None = None,
    end_angle: float | None = None,
) -> np.ndarray:
    new_points = points.copy()
    offset_array = offset_distance / sin_half
    new_points[:, 0] -= offset_array * cos_theta_mid
    new_points[:, 1] -= offset_array * sin_theta_mid
    if start_angle is not None:
        sa = start_angle * np.pi / 180
        new_points[0, :] = points[0, :] + (
            np.sin(sa) * offset_array[0],
            -np.cos(sa) * offset_array[0],
        )
    if end_angle is not None:
        ea = end_angle * np.pi / 180
        new_points[-1, :] = points[-1, :] + (
            np.sin(ea) * offset_array[-1],
            -np.cos(ea) * offset_array[-1],
        )
    return new_points


def _apply_offsets(
    points: np.ndarray,
    upper: np.ndarray,
    lower: np.ndarray,
    ctm: np.ndarray,
    stm: np.ndarray,
    sin_half: np.ndarray,
    start_angle: float | None = None,
    end_angle: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    return (
        _offset_curve_from_directions(
            points, upper, ctm, stm, sin_half, start_angle, end_angle
        ),
        _offset_curve_from_directions(
            points, lower, ctm, stm, sin_half, start_angle, end_angle
        ),
    )


def _section_ports(
    bands: Sequence[tuple[tuple[int, int], float, float]],
    ports: dict[int, tuple[str, str, str]] | None,
    cores: Sequence[int],
) -> dict[int, tuple[str, str, str]]:
    """Choose extrusion ports; explicit maps override the index convention."""
    if ports is not None:
        return ports
    order = [*cores, *(i for i in range(len(bands)) if i not in cores)]
    return {
        i: (f"o{2 * n + 1}", f"o{2 * n + 2}", "optical") for n, i in enumerate(order)
    }


def _core_aperture(
    endpoint: _gdsf.CrossSection, index: int, origin: float
) -> _gdsf.CrossSection:
    """Express the whole face about one core's port, not the path spine."""
    cores = endpoint.core_bands
    if index == cores[0] and origin == 0:
        return endpoint
    bands = [(layer, lo - origin, hi - origin) for layer, lo, hi in endpoint.bands()]
    # Scalar layer and width come from the first designated slot. Put the
    # selected core there; the other cores and auxiliaries stay physical.
    first = cores[0]
    bands[first], bands[index] = bands[index], bands[first]
    tolerances = dict(endpoint.simplify)
    slots = {first: index, index: first}
    return _gdsf.CrossSection(
        endpoint.name,
        bands,
        cores,
        endpoint.radius_min,
        domain=endpoint.domain,
        simplify=sorted((slots.get(i, i), t) for i, t in tolerances.items()),
    )


def _add_section_port(
    component: _gdsf.Component,
    name: str,
    port_type: str | None,
    endpoint: _gdsf.CrossSection,
    index: int,
    points1: np.ndarray,
    points2: np.ndarray,
    end: int,
    angle: float,
) -> None:
    if not name:
        return
    a, b = points1[end], points2[end]
    center = (a + b) / 2
    width = float(np.linalg.norm(a - b))
    layer, low, high = endpoint.bands()[index]
    if index in endpoint.core_bands and math.isclose(
        width, high - low, rel_tol=0, abs_tol=1e-9
    ):
        # Translate by whole DBU so odd bands keep both edges. For a
        # multiband face the port origin must move by the same amount.
        grid = _gdsf.dbu()
        lo, hi = round(low / grid), round(high / grid)
        origin = (lo + hi) // 2
        if (lo + hi) % 2 and len(endpoint.bands()) > 1:
            center = b + (a - b) * ((origin - lo) / (hi - lo))
        profile = _core_aperture(endpoint, index, origin * grid)
    else:
        # This port is already at the swept band's own center, not the
        # profile origin. Keep the measured span, snapping it only once.
        grid = _gdsf.dbu()
        span = math.floor(width / grid + 0.5)
        half = span // 2
        profile = _gdsf.CrossSection(
            "rect",
            [(layer, -half * grid, (span - half) * grid)],
            domain=endpoint.domain,
        )
    component.add_port(
        name,
        x=float(center[0]),
        y=float(center[1]),
        angle=angle,
        cross_section=profile,
        port_type=port_type,
        mirror=end == 0 and profile.is_asymmetric(),
    )


@mirrors(
    "gdsfactory.path.extrude_transition",
    removed={
        "all_angle": "gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return",
    },
    type_divergence={
        "return": "gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle)",
    },
    adds=("hidden", "ports", "section_pairs", "simplify", "skip_transition"),
)
def extrude_transition(
    p: Path,
    transition: Transition | TransitionAsymmetric,
    all_angle: Annotated[
        bool,
        MirrorRemoved(
            "gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return"
        ),
    ] = False,
    *,
    ports: dict[int, tuple[str, str, str]] | None = None,
    section_pairs: Sequence[tuple[int | None, int | None]] | None = None,
    skip_transition: Sequence[int] = (),
    hidden: Sequence[int] = (),
    simplify: Annotated[float | None, MirrorAdded] = None,
) -> Annotated[
    Component,
    MirrorTypeDivergence(
        "gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle)"
    ),
]:
    """Extrude paired strips between two cross-sections, as gdsfactory9's.

    Re-modeled: `simplify` and `all_angle` are not honored. Each core port
    carries the endpoint profile relative to that port, including auxiliary
    bands. Auxiliary ports describe only their own strip.

    Args:
        p: Path to extrude.
        transition: Transition or TransitionAsymmetric object describing the cross-sections and default transition types.
        all_angle: [removed: gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return] if True, returns a ComponentAllAngle.
        ports: Map original input band indices to port names and type. Default
            names count input cores first, then auxiliary bands, then output bands
            that start from a tip. A strip has no port at its tip.
        section_pairs: Explicit pairs of original input and output band indices.
            None in a pair is a tip, `transition.tip_width` wide, and bands that
            no pair names are skipped. By default, cores pair in profile order and
            auxiliary bands pair by layer and occurrence, and
            `transition.unpaired` says what happens to the others.
        skip_transition: Skip transition.
        hidden: Hidden.
        simplify: [review -> pending: polygon simplification tolerance can be forwarded to Rust extrusion] Simplify.

    Returns:
        [type_divergence: gdsfactory10 returns unified Component instead of gdsfactory9's AnyComponent (Component | ComponentAllAngle)] Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf

        xs1 = gf.cross_section.strip(width=0.5)
        xs2 = gf.cross_section.strip(width=1.5)
        t = gf.path.transition(xs1, xs2)
        gf.path.extrude_transition(gf.path.straight(length=10), t).plot()
        ```
    """
    from gdsfactory._gdsf import Component
    from gdsfactory.cross_section.base import Transition, TransitionAsymmetric
    from gdsfactory.pdk import get_cross_section

    if not isinstance(transition, (Transition, TransitionAsymmetric)):
        raise TypeError("Expected Transition or TransitionAsymmetric")
    if transition.cross_section1 is None or transition.cross_section2 is None:
        raise ValueError("a transition requires two cross-sections")
    x1 = get_cross_section(transition.cross_section1)
    x2 = get_cross_section(transition.cross_section2)
    s1, s2 = x1.bands(), x2.bands()
    from gdsfactory.cross_section.utils import (
        _sweep_bands,
        _transition_pairs,
        _transition_sweeps,
    )

    # `faces` pairs the strips whose ports share a name: the two cores of a
    # silicon to nitride transition are the ends of one waveguide.
    faces: list[tuple[int | None, int | None]]
    sweeps: list[tuple[int | None, int | None]]
    if section_pairs is None:
        pairs = _transition_pairs(s1, s2, x1.core_bands, x2.core_bands)
        faces = [*pairs]
        sweeps = _transition_sweeps(
            x1, x2, pairs, transition.unpaired, skip=skip_transition
        )
        # A pair on two layers draws nothing by default, but has its ports.
        if transition.unpaired != "tip":
            sweeps = faces
    else:
        faces = sweeps = list(section_pairs)
    sweeps = [(i, j) for i, j in sweeps if i is None or i not in skip_transition]
    bands = _sweep_bands(s1, s2, sweeps, transition.tip_width)
    if isinstance(transition, TransitionAsymmetric):
        wt1, wt2 = transition.width_type1, transition.width_type2
        ot1, ot2 = transition.offset_type1, transition.offset_type2
    else:
        wt1 = wt2 = transition.width_type
        ot1 = ot2 = transition.offset_type

    lengths = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(p.points, axis=0), axis=1)))
    )
    t = lengths / lengths[-1]

    def interpolate(
        kind: str | Callable[[np.ndarray, float, float], np.ndarray], a: float, b: float
    ) -> np.ndarray:
        if not isinstance(kind, str):
            return kind(t, a, b)
        return {
            "linear": _linear_transition,
            "sine": _sinusoidal_transition,
            "parabolic": _parabolic_transition,
        }[kind](a, b)(t)

    selected_ports = _section_ports(s1, ports, x1.core_bands)
    partners = {j: i for i, j in faces if i is not None and j is not None}
    # The strips at the end that share no face with the start have their own names.
    others = [j for _, j in sweeps if j is not None and j not in partners]
    end_ports = {
        j: (f"o{2 * n + 1}", f"o{2 * n + 2}", "optical")
        for n, j in enumerate(others, start=len(s1))
        if ports is None
    }
    c = Component()
    c.name = (
        "transition_"
        + "/".join(f"{layer}-{lo:g}-{hi:g}" for layer, lo, hi in s1)
        + "__"
        + "/".join(f"{layer}-{lo:g}-{hi:g}" for layer, lo, hi in s2)
    )
    directions = _compute_offset_directions(p.points)
    for (i, j), (first, last) in zip(sweeps, bands):
        layer_a, lo_a, hi_a = first
        layer_b, lo_b, hi_b = last
        o1, o2 = (lo_a + hi_a) / 2, (lo_b + hi_b) / 2
        upper = (
            interpolate(ot1, o1, o2) + interpolate(wt1, hi_a - lo_a, hi_b - lo_b) / 2
        )
        lower = (
            interpolate(ot2, o1, o2) - interpolate(wt2, hi_a - lo_a, hi_b - lo_b) / 2
        )
        points1, points2 = _apply_offsets(
            p.points,
            upper,
            lower,
            *directions,
            start_angle=p.start_angle,
            end_angle=p.end_angle,
        )
        if i not in hidden and layer_a == layer_b and p.length() > 1e-3:
            c.add_polygon(np.concatenate((points1, points2[::-1])), tuple(layer_a))
        if i is not None and i in selected_ports:
            start, _, port_type = selected_ports[i]
            # The start port of an asymmetric profile is the reflected one, as
            # gdsfactory's.
            _add_section_port(
                c,
                start,
                port_type if ports is not None else None,
                x1,
                i,
                points1,
                points2,
                0,
                (p.start_angle + 180) % 360,
            )
        source = i if (i, j) in faces else partners.get(j)
        named = end_ports.get(j) if source is None else selected_ports.get(source)
        if j is not None and named is not None:
            _, end, port_type = named
            _add_section_port(
                c,
                end,
                port_type if ports is not None else None,
                x2,
                j,
                points1,
                points2,
                -1,
                p.end_angle,
            )
    c.info["length"] = p.length()
    return c


@mirrors("gdsfactory.path.reflect_points")
def reflect_points(
    points: NDArray[np.float64],
    p1: tuple[float, float] = (0, 0),
    p2: tuple[float, float] = (1, 0),
) -> NDArray[np.float64]:
    """Reflect points across the line `p1`-`p2`, as gdsfactory9's.

    Args:
        points: array-like[N][2].
        p1: Coordinates of the start of the reflecting line.
        p2: Coordinates of the end of the reflecting line.

    Returns:
        A new set of points that are reflected across ``p1`` and ``p2``.

    Example:
        ```gdsf
        from gdsfactory.path import reflect_points

        reflect_points([[1.0, 2.0], [3.0, 4.0]], p1=(0, 0), p2=(1, 0)).round(3).tolist()
        ```
    """
    original_shape = np.shape(points)
    points = np.atleast_2d(kdb._points_um(points))
    return_single_point = len(original_shape) == 1
    p1_array = np.asarray(kdb._point_um(p1))
    p2_array = np.asarray(kdb._point_um(p2))
    line_vec = p2_array - p1_array
    line_vec_norm = np.linalg.norm(line_vec) ** 2
    proj = np.sum(line_vec * (points - p1_array), axis=-1, keepdims=True)
    reflected = 2 * (p1_array + (p2_array - p1_array) * proj / line_vec_norm) - points
    return reflected[0] if return_single_point else reflected


def _compute_segments(
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`(points, normals, ds, theta, dtheta)` for a waypoint path."""
    import warnings

    points = np.asarray(kdb._points_um(points), dtype=float)
    normals = np.diff(points, axis=0)
    if np.any(np.linalg.norm(normals, axis=1) < 1e-6):
        warnings.warn(
            "Zero-length segments (duplicate consecutive points)",
            RuntimeWarning,
            stacklevel=3,
        )
    normals = (normals.T / np.linalg.norm(normals, axis=1)).T
    dx = np.diff(points[:, 0])
    dy = np.diff(points[:, 1])
    ds = np.sqrt(dx**2 + dy**2)
    theta = np.degrees(np.arctan2(dy, dx))
    dtheta = np.diff(theta)
    dtheta = dtheta - 360 * np.floor((dtheta + 180) / 360)
    return points, normals, ds, theta, dtheta


@mirrors("gdsfactory.path.smooth")
def smooth(
    points: NDArray[np.float64] | Path,
    radius: float = 4.0,
    bend: PathFactory | None = None,
) -> Path:
    """A smooth `Path` from a series of waypoints, as gdsfactory9's.

    Args:
        points: array-like[N][2] List of waypoints for the path to follow.
        radius: radius of curvature, passed to `bend`.
        bend: bend function that returns a path that round corners.

    Returns:
        Constructed path.

    Example:
        ```gdsf
        import gdsfactory as gf

        p = gf.path.smooth([(0, 0), (15, 0), (15, 15), (30, 15)], radius=4.0)
        p.extrude(gf.cross_section.strip()).plot()
        ```
    """
    if bend is None:
        bend = euler
    if isinstance(points, Path):
        points = points.points
    points, normals, ds, theta, dtheta = _compute_segments(points)
    colinear = np.concatenate([[False], np.abs(dtheta) < 1e-6, [False]])
    if np.any(colinear):
        points, normals, ds, theta, dtheta = _compute_segments(points[~colinear, :])
    if np.any(np.abs(np.abs(dtheta) - 180) < 1e-6):
        raise ValueError("smooth() received points which double-back on themselves")

    paths = []
    radii = []
    for dt in dtheta:
        p = bend(radius=radius, angle=dt)
        chord = np.linalg.norm(p.points[-1, :] - p.points[0, :])
        radii.append(np.abs((chord / 2) / np.sin(np.radians(dt / 2))))
        paths.append(p)

    d = np.abs(np.array(radii) / np.tan(np.radians(180 - dtheta) / 2))
    encroachment = np.concatenate([[0], d]) + np.concatenate([d, [0]])
    if np.any(encroachment > ds):
        raise ValueError("smooth(): Not enough distance between points to fit curves.")
    p1 = points[1:-1, :] - normals[:-1, :] * d[:, np.newaxis]

    new_points = [np.array([points[0, :]])]
    for n in range(len(dtheta)):
        p = paths[n]
        p.rotate(theta[n])
        p.move(p1[n])
        new_points.append(p.points)
    new_points.append(np.array([points[-1, :]]))

    path = Path()
    path.append(np.concatenate(new_points))
    path.rotate(float(theta[0]))
    path.move(tuple(points[0, :]))
    path.start_angle = theta[0]
    path.end_angle = theta[-1]
    return path


@mirrors("gdsfactory.path.spiral_archimedean")
def spiral_archimedean(
    min_bend_radius: float,
    separation: float,
    number_of_loops: float,
    npoints: int,
) -> Path:
    """An Archimedean spiral path, as gdsfactory9's.

    Args:
        min_bend_radius: Inner radius of the spiral.
        separation: Half the radial separation between loops in um. The current formula is retained for compatibility with existing layouts, so adjacent turns are separated by ``2 * separation``.
        number_of_loops: number of loops.
        npoints: number of Points.

    Returns:
        Constructed path.

    Example:
        ```gdsf
        import gdsfactory as gf

        p = gf.path.spiral_archimedean(min_bend_radius=5, separation=2, number_of_loops=2, npoints=400)
        p.extrude(gf.cross_section.strip()).plot()
        ```
    """
    theta = np.linspace(0, number_of_loops * 2 * np.pi, int(npoints))
    points = (separation / np.pi * theta + min_bend_radius)[:, None] * np.column_stack(
        (np.sin(theta), np.cos(theta))
    )
    return Path(points)


@mirrors("gdsfactory.path.straight")
def straight(length: float = 10.0, npoints: int = 2) -> Path:
    """A straight path, as gdsfactory9's ``straight``.

    Args:
        length: of straight.
        npoints: number of points.

    Returns:
        Constructed path.

    Example:
        ```gdsf
        import gdsfactory as gf

        p = gf.path.straight(length=15)
        p.extrude(gf.cross_section.strip()).plot()
        ```
    """
    if length < 0:
        raise ValueError(f"length = {length} needs to be > 0")
    x = np.linspace(0, length, npoints)
    path = Path()
    path.append(np.array((x, x * 0)).T)
    path.end_angle = 0.0
    return path


def _topic_theta_of_s(s: np.ndarray, Rc: float, theta_p: float) -> np.ndarray:
    """Accumulated angle along the TOP spiral section."""
    return (4 * Rc * theta_p * s**3 - s**4) / (16 * Rc**4 * theta_p**3)


def _topic_x0_y0(Rc: float, theta_p: float, n: int = 2000) -> tuple[float, float]:
    """The circular arc's centre `(x0, y0)`, by a trapezoid rule (no scipy)."""
    s_max = 2 * Rc * theta_p
    s = np.linspace(0, s_max, n)
    theta = _topic_theta_of_s(s, Rc, theta_p)
    x0 = np.sum(
        (np.cos(theta[:-1]) + np.cos(theta[1:])) / 2 * np.diff(s)
    ) - Rc * np.sin(theta_p)
    y0 = np.sum(
        (np.sin(theta[:-1]) + np.sin(theta[1:])) / 2 * np.diff(s)
    ) + Rc * np.cos(theta_p)
    return float(x0), float(y0)


def _topic_top_coordinates(
    Rc: float, theta_p: float, n_points: int = 300
) -> tuple[np.ndarray, np.ndarray]:
    """`(x, y)` along the TOP section, by cumulative trapezoids."""
    l_max = 2 * Rc * theta_p
    l_vals = np.linspace(0, l_max, n_points)
    theta_vals = _topic_theta_of_s(l_vals, Rc, theta_p)
    steps = np.diff(l_vals)
    x_top = np.concatenate(
        [
            [0.0],
            np.cumsum((np.cos(theta_vals[:-1]) + np.cos(theta_vals[1:])) / 2 * steps),
        ]
    )
    y_top = np.concatenate(
        [
            [0.0],
            np.cumsum((np.sin(theta_vals[:-1]) + np.sin(theta_vals[1:])) / 2 * steps),
        ]
    )
    return x_top, y_top


def _bisect(
    equation: Callable[[float], float],
    lo: float,
    hi: float,
    iterations: int = 200,
) -> float:
    """A root of `equation` in `[lo, hi]` by bisection."""
    f_lo = equation(lo)
    f_hi = equation(hi)
    if f_lo == 0:
        return lo
    if f_hi == 0:
        return hi
    if f_lo * f_hi > 0:
        raise RuntimeError(f"No sign change in [{lo}, {hi}]")
    for _ in range(iterations):
        mid = (lo + hi) / 2
        f_mid = equation(mid)
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


@mirrors("gdsfactory.path.topic")
def topic(
    radius: float = 10.0,
    angle: float = 90.0,
    p: float = 0.1,
    npoints: int = 100,
) -> Path:
    """A Third Order Polynomial Interconnected Circular bend, as gdsfactory9's.

    Re-modeled: the integrals are trapezoids and the root find is bisection
    (gdsfactory10 has no scipy).

    Args:
        radius: radius at the start and end of bend.
        angle: total angle of the curve in degrees.
        p: used to calculate the angle of the bend at the end of TOP / start of circular arc, as p*angle. It should be within [0, 0.5).
        npoints: Number of points used per 360 degrees.

    Returns:
        Constructed path.

    Example:
        ```gdsf
        import gdsfactory as gf

        p = gf.path.topic(radius=10, angle=90, p=0.1)
        p.extrude(gf.cross_section.strip()).plot()
        ```
    """
    if p < 0.0 or p >= 0.5:
        raise ValueError(
            "topic() requires the transition angle to be in [0, 0.5*angle)"
        )
    if abs(angle) <= 1e-6:
        raise ValueError("The bend's total angle should be larger than 1e-6.")
    if p < 1e-4:
        path = arc(radius=radius, angle=angle, npoints=npoints)
        path.end_angle = angle % 360
        path.info["Rmin"] = radius
        return path

    theta_t = np.radians(abs(angle))
    theta_p = p * theta_t

    def constraint(Rc: float) -> float:
        if Rc <= 0:
            return 1e9
        x0, y0 = _topic_x0_y0(Rc, theta_p)
        return float(x0 * np.cos(theta_t / 2) + (y0 - radius) * np.sin(theta_t / 2))

    Rc = _bisect(constraint, 1e-3 * radius, radius)
    x0, y0 = _topic_x0_y0(Rc, theta_p)

    n_points_circ = int(npoints * (Rc * (theta_t - 2 * theta_p)) / (radius * theta_t))
    n_points_top = max(2, (npoints - n_points_circ) // 2)
    if 2 * n_points_top + n_points_circ == npoints - 1:
        n_points_circ += 1

    x_top, y_top = _topic_top_coordinates(Rc, theta_p, n_points=n_points_top)

    theta_list = np.linspace(theta_p, theta_t - theta_p, num=n_points_circ + 2)
    x_arc = np.array([x0 + Rc * np.sin(t) for t in theta_list[1:-1]])
    y_arc = np.array([y0 - Rc * np.cos(t) for t in theta_list[1:-1]])

    dist = np.sqrt(x_top**2 + (radius - y_top) ** 2)
    thetas = np.arcsin(np.clip(x_top / dist, -1, 1))
    x_top_prime = (dist * np.sin(theta_t - thetas))[::-1]
    y_top_prime = (radius - dist * np.cos(theta_t - thetas))[::-1]

    points = np.column_stack(
        (
            np.concatenate([x_top, x_arc, x_top_prime]),
            np.concatenate([y_top, y_arc, y_top_prime]),
        )
    )
    if angle < 0:
        # A negative angle mirrors the path about the x axis, as in euler.
        points[:, 1] *= -1
    path = Path()
    path.points = points
    path.end_angle = angle % 360
    path.info["Rmin"] = Rc
    return path


@mirrors("gdsfactory.path.transition", adds=("tip_width", "unpaired"))
def transition(
    cross_section1: CrossSectionSpec,
    cross_section2: CrossSectionSpec,
    width_type: WidthTypes | Callable[[np.ndarray, float, float], np.ndarray] = "sine",
    offset_type: WidthTypes | Callable[[np.ndarray, float, float], np.ndarray] = "sine",
    *,
    unpaired: Literal["drop", "tip", "error"] | None = None,
    tip_width: float | Mapping[str, float] | Mapping[LayerSpec, float] | None = None,
) -> Transition:
    """A smoothly-transitioning `Transition` between two cross-sections.

    Re-modeled: the common-layer check uses the cross-sections' bands.

    Args:
        cross_section1: First CrossSection.
        cross_section2: Second CrossSection.
        width_type: 'sine', 'parabolic', 'linear' or Callable. type of width transition used if any widths are different between the two input CrossSections.
        offset_type: 'sine', 'parabolic', 'linear' or Callable. type of width transition used if any widths are different between the two input CrossSections.
        unpaired: what happens to a strip that has no partner on its layer in the
            other cross-section. "tip" tapers it to `tip_width` at the end it is
            missing from, around its own centre. "drop" leaves it out, "error"
            raises, and None leaves it out with a warning.
        tip_width: width of the tips in um, for every layer or by layer.

    Returns:
        Result of type `Transition`.

    Example:
        ```gdsf
        import gdsfactory as gf

        t = gf.path.transition(gf.cross_section.strip(width=0.5), gf.cross_section.strip(width=2.0))
        gf.path.straight(length=10).extrude_transition(t).plot()
        ```
    """
    from gdsfactory.cross_section.base import Transition
    from gdsfactory.pdk import get_cross_section

    x1 = get_cross_section(cross_section1)
    x2 = get_cross_section(cross_section2)
    layers1 = {band[0] for band in x1.bands()}
    layers2 = {band[0] for band in x2.bands()}
    if unpaired != "tip" and not layers1.intersection(layers2):
        raise ValueError(
            f"transition() found no common layers X1 {layers1} and X2 {layers2}. "
            "Pass unpaired='tip' and a tip_width to taper each strip to a tip"
        )
    return Transition(x1, x2, width_type, offset_type, unpaired, tip_width)


@mirrors("gdsfactory.path.transition_adiabatic")
def transition_adiabatic(
    w1: float,
    w2: float,
    neff_w: Callable[[float], float],
    wavelength: float = 1.55,
    alpha: float = 1,
    max_length: float = 200,
    num_points_ODE: int = 2000,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The points of an optimal adiabatic transition, as gdsfactory9's.

    Integrates `dx/dW = neff(W)*W/(alpha*wavelength)` between the requested
    widths, then samples the full length including both endpoints. Raises
    `ValueError` if the required length exceeds `max_length`.

    Args:
        w1: start width in um.
        w2: end width in um.
        neff_w: effective index as a function of a scalar width.
        wavelength: wavelength, in same units as widths.
        alpha: parameter that scales the rate of width change - closer to 0 means longer and more adiabatic; - 1 is the intuitive limit beyond which higher order modes are excited; - [2] reports good performance up to 1.4 for fundamental TE in SOI (for multiple core thicknesses).
        max_length: maximum length in um.
        num_points_ODE: number of samplings points for the ODE solve. References: [1] Burns, W. K., et al. "Optical waveguide parabolic coupling horns." Appl. Phys. Lett., vol. 30, no. 1, 1 Jan. 1977, pp. 28-30, doi:10.1063/1.89199. [2] Fu, Yunfei, et al. "Efficient adiabatic silicon-on-insulator waveguide taper." Photonics Res., vol. 2, no. 3, 1 June 2014, pp. A41-A44, doi:10.1364/PRJ.2.000A41.

    Returns:
        Result of type `tuple[NDArray[np.float64], NDArray[np.float64]]`.

    Example:
        ```gdsf
        from gdsfactory.path import transition_adiabatic

        x, w = transition_adiabatic(0.5, 2.0, neff_w=lambda width: 2.4 + 0.2 * width)
        (len(x), round(float(x[-1]), 2))
        ```
    """
    from gdsfactory.component_functions import _geometry

    # Use one interval per sample for scalar callbacks. The taper cell can
    # afford a finer grid because its model evaluates the array at once.
    return _geometry.transition_adiabatic(
        w1,
        w2,
        np.vectorize(neff_w, otypes=[float]),
        wavelength,
        alpha,
        max_length,
        num_points_ODE,
        substeps=1,
    )


@mirrors("gdsfactory.path.transition_asymmetric", adds=("tip_width", "unpaired"))
def transition_asymmetric(
    cross_section1: CrossSectionSpec,
    cross_section2: CrossSectionSpec,
    width_type1: WidthTypes | Callable[[np.ndarray, float, float], np.ndarray] = "sine",
    width_type2: WidthTypes | Callable[[np.ndarray, float, float], np.ndarray] = "sine",
    offset_type1: WidthTypes
    | Callable[[np.ndarray, float, float], np.ndarray] = "sine",
    offset_type2: WidthTypes
    | Callable[[np.ndarray, float, float], np.ndarray] = "sine",
    *,
    unpaired: Literal["drop", "tip", "error"] | None = None,
    tip_width: float | Mapping[str, float] | Mapping[LayerSpec, float] | None = None,
) -> TransitionAsymmetric:
    """A `TransitionAsymmetric` between two cross-sections, as gdsfactory9's.

    Args:
        cross_section1: First CrossSection.
        cross_section2: Second CrossSection.
        width_type1: transition type for lower edge width.
        width_type2: transition type for upper edge width.
        offset_type1: transition type for lower edge offset.
        offset_type2: transition type for upper edge offset.
        unpaired: what happens to a strip that has no partner on its layer in the
            other cross-section. "tip" tapers it to `tip_width` at the end it is
            missing from, around its own centre. "drop" leaves it out, "error"
            raises, and None leaves it out with a warning.
        tip_width: width of the tips in um, for every layer or by layer.

    Returns:
        Result of type `TransitionAsymmetric`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.path import transition_asymmetric

        t = transition_asymmetric(gf.cross_section.strip(width=0.5), gf.cross_section.strip(width=1.5))
        gf.path.straight(length=10).extrude_transition(t).plot()
        ```
    """
    from gdsfactory.cross_section.base import TransitionAsymmetric
    from gdsfactory.pdk import get_cross_section

    x1 = get_cross_section(cross_section1)
    x2 = get_cross_section(cross_section2)
    layers1 = {band[0] for band in x1.bands()}
    layers2 = {band[0] for band in x2.bands()}
    if unpaired != "tip" and not layers1.intersection(layers2):
        raise ValueError(
            f"transition_asymmetric() found no common layers X1 {layers1} and X2 {layers2}. "
            "Pass unpaired='tip' and a tip_width to taper each strip to a tip"
        )
    return TransitionAsymmetric(
        x1,
        x2,
        width_type1,
        width_type2,
        offset_type1,
        offset_type2,
        unpaired,
        tip_width,
    )


@mirrors("gdsfactory.path.transition_exponential")
def transition_exponential(
    y1: float,
    y2: float,
    exp: float = 0.5,
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """The function for an exponential width transition, as gdsfactory9's.

    Args:
        y1: start width in um.
        y2: end width in um.
        exp: exponent.

    Returns:
        Result of type `Callable[[NDArray[np.float64]], NDArray[np.float64]]`.

    Example:
        ```gdsf
        from gdsfactory.path import transition_exponential

        fn = transition_exponential(0.5, 2.0, exp=0.5)
        round(float(fn(0.5)), 3)
        ```
    """
    return lambda t: y1 + (y2 - y1) * t**exp
