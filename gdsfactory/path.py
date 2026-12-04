"""You can define a path with a list of points combined with a cross-section.

A path can be extruded using any CrossSection returning a Component
The CrossSection defines the layer numbers, widths and offsets

Adapted from PHIDL https://github.com/amccaugh/phidl/ by Adam McCaughan
"""

from __future__ import annotations

import hashlib
import math
import warnings
from collections.abc import Callable, Collection, Sequence
from typing import Any, Literal, NamedTuple, TypeVar, cast, overload

import kfactory as kf
import klayout.db as kdb
import numpy as np
import numpy.typing as npt
from kfactory.conf import CheckInstances
from kfactory.geometry import UMGeometricObject
from numpy import mod
from scipy import optimize

import gdsfactory as gf
from gdsfactory._cell import cell
from gdsfactory.component import Component, ComponentAllAngle
from gdsfactory.component_layout import (
    rotate_points,
)
from gdsfactory.cross_section import (
    CrossSection,
    Transition,
    TransitionAsymmetric,
)
from gdsfactory.typings import (
    AngleInDegrees,
    AnyComponent,
    ComponentSpec,
    CrossSectionSpec,
    LayerSpec,
    WidthTypes,
)


def _simplify(
    points: npt.NDArray[np.floating[Any]], tolerance: float
) -> npt.NDArray[np.floating[Any]]:
    import shapely.geometry as sg

    ls = sg.LineString(points)
    ls_simple = ls.simplify(tolerance=tolerance)
    return np.asarray(ls_simple.coords)


def reflect_points(
    points: npt.NDArray[np.floating[Any]],
    p1: tuple[float, float] = (0, 0),
    p2: tuple[float, float] = (1, 0),
) -> npt.NDArray[np.float64]:
    """Reflects points across the line formed by p1 and p2.

    from https://github.com/amccaugh/phidl/pull/181

    ``points`` may be input as either single points [1,2] or array-like[N][2],
    and will return in kind.

    Args:
        points: array-like[N][2]
        p1: Coordinates of the start of the reflecting line.
        p2: Coordinates of the end of the reflecting line.

    Returns:
        A new set of points that are reflected across ``p1`` and ``p2``.
    """
    original_shape = np.shape(points)
    points = np.atleast_2d(points)
    return_single_point = len(original_shape) == 1
    p1_array = np.asarray(p1)
    p2_array = np.asarray(p2)

    line_vec = p2_array - p1_array
    line_vec_norm = np.linalg.norm(line_vec) ** 2

    # Compute reflection
    proj = np.sum(line_vec * (points - p1_array), axis=-1, keepdims=True)
    reflected_points = (
        2 * (p1_array + (p2_array - p1_array) * proj / line_vec_norm) - points
    )
    return reflected_points[0] if return_single_point else reflected_points  # type: ignore[no-any-return]


class Path(UMGeometricObject):
    """You can extrude a Path with a CrossSection to create a Component.

    Parameters:
        path: array-like[N][2], Path, or list of Paths.

    """

    def __init__(
        self,
        path: npt.NDArray[np.floating[Any]]
        | Path
        | list[tuple[float, float]]
        | None = None,
        start_angle: float | None = None,
        end_angle: float | None = None,
    ) -> None:
        """Initializes a Path.

        Args:
            path: array-like[N][2], Path, or list of Paths.
            start_angle: optional angle in degrees at the start of the path.
                Overrides the angle inferred from the points.
            end_angle: optional angle in degrees at the end of the path.
                Overrides the angle inferred from the points.
        """
        self.points: npt.NDArray[np.floating[Any]] = np.array(
            [[0, 0]], dtype=np.float64
        )
        self.start_angle: float = 0
        self.end_angle: float = 0
        self.info: dict[str, Any] = {}
        if path is not None:
            if isinstance(path, Path):
                self.points = np.array(path.points, dtype=np.float64)
                self.start_angle = path.start_angle
                self.end_angle = path.end_angle
                self.info = {}
            elif (
                (np.asarray(path, dtype=object).ndim == 2)
                and np.issubdtype(np.array(path).dtype, np.number)
                and (np.shape(path)[1] == 2)
            ):
                self.points = np.array(path, dtype=np.float64)
                if len(self.points) > 1:
                    nx1, ny1 = self.points[1] - self.points[0]
                    self.start_angle = np.arctan2(ny1, nx1) / np.pi * 180
                    nx2, ny2 = self.points[-1] - self.points[-2]
                    self.end_angle = np.arctan2(ny2, nx2) / np.pi * 180
            elif np.asarray(path, dtype=object).size > 1:
                self.append(path)
            else:
                raise ValueError(
                    "Path() the `path` argument must be either blank, a path Object, "
                    "an array-like[N][2] list of points, or a list of these"
                )
        if start_angle is not None:
            self.start_angle = mod(start_angle, 360)
        if end_angle is not None:
            self.end_angle = mod(end_angle, 360)

    def __repr__(self) -> str:
        """Returns path points."""
        return (
            f"Path(start_angle={self.start_angle}, "
            f"end_angle={self.end_angle}, "
            f"points={self.points})"
        )

    def __len__(self) -> int:
        """Returns path points."""
        return len(self.points)

    def __iadd__(self, path_or_points: npt.NDArray[np.floating[Any]] | Path) -> Path:
        """Adds points to current path."""
        return self.append(path_or_points)

    def __add__(self, path: npt.NDArray[np.floating[Any]] | Path) -> Path:
        """Returns new path concatenating current and new path."""
        new = self.copy()
        return new.append(path)

    @property
    def kcl(self) -> kf.KCLayout:
        return gf.kcl

    def transform(
        self,
        trans: kdb.Trans | kdb.DTrans | kdb.ICplxTrans | kdb.DCplxTrans,
        /,
    ) -> Any:
        """Transforms the Path in place.

        Applies a transformation as a magnification, then a mirroring at
        the x-axis, then a rotation, then a displacement, following KLayout.

        Args:
            trans: the transformation to apply.
        """
        if isinstance(trans, kdb.DCplxTrans):
            trans_ = trans
        elif isinstance(trans, kdb.DTrans):
            trans_ = kdb.DCplxTrans(trans)
        elif isinstance(trans, kdb.Trans):
            trans_ = kdb.DCplxTrans(trans.to_dtype(gf.kcl.dbu))
        else:
            trans_ = trans.to_itrans(gf.kcl.dbu)

        new_points = np.asarray(self.points, dtype=np.float64)

        if trans_.mag != 1:
            new_points = new_points * trans_.mag

        if trans_.mirror:
            new_points = new_points * np.array([1.0, -1.0])

        if trans_.angle != 0:
            angle_rad = np.radians(trans_.angle)
            cos_angle = np.cos(angle_rad)
            sin_angle = np.sin(angle_rad)

            rotation_matrix = np.array(
                [
                    [cos_angle, sin_angle],
                    [-sin_angle, cos_angle],
                ]
            )
            new_points = np.dot(new_points, rotation_matrix)

        new_points = new_points + np.array([trans_.disp.x, trans_.disp.y])

        self.points = new_points
        sign = -1 if trans_.mirror else 1
        self.start_angle = mod(sign * self.start_angle + trans_.angle, 360)
        self.end_angle = mod(sign * self.end_angle + trans_.angle, 360)

    def dbbox(self, layer: int | None = None) -> kdb.DBox:
        return kdb.DBox(*self.bbox_np().flatten())

    def ibbox(self, layer: int | None = None) -> kdb.Box:
        return kdb.Box(*map(gf.kcl.to_dbu, self.bbox_np().flatten()))

    def bbox_np(self) -> npt.NDArray[np.float64]:
        """Returns the bounding box of the Path as a numpy array."""
        return np.array(
            [
                (np.min(self.points[:, 0]), np.min(self.points[:, 1])),
                (np.max(self.points[:, 0]), np.max(self.points[:, 1])),
            ],
            dtype=np.float64,
        )

    def append(
        self,
        path: npt.NDArray[np.floating[Any]]
        | Path
        | list[Path]
        | list[tuple[float, float]],
    ) -> Path:
        """Attach Path to the end of this Path.

        The input path automatically rotates and translates such that it continues
        smoothly from the previous segment.

        Args:
            path: Path, array-like[N][2], or list of Paths. The input path that will be appended.
        """
        # If appending another Path, load relevant variables
        if isinstance(path, Path):
            start_angle = path.start_angle
            end_angle = path.end_angle
            points = path.points
        # If array[N][2]
        elif (
            (np.asarray(path, dtype=object).ndim == 2)
            and not isinstance(path[0], Path)
            and np.issubdtype(np.array(path).dtype, np.number)
            and (np.asarray(path).shape[1] == 2)
        ):
            points = np.asarray(path, dtype=np.float64)
            start_angle, end_angle = 0, 0
            if len(points) > 1:
                nx1, ny1 = points[1] - points[0]
                start_angle = np.arctan2(ny1, nx1) / np.pi * 180
                nx2, ny2 = points[-1] - points[-2]
                end_angle = np.arctan2(ny2, nx2) / np.pi * 180
        elif isinstance(path, list):
            for p in path:
                self.append(p)  # type: ignore[arg-type]
            return self
        else:
            raise ValueError(
                "Path.append() the `path` argument must be either "
                "a Path object, an array-like[N][2] list of points, or a list of these"
            )

        # Connect beginning of new points with old points
        points = rotate_points(points, angle=self.end_angle - start_angle)
        points += self.points[-1, :] - points[0, :]

        # Update end angle
        self.end_angle = mod(end_angle + self.end_angle - start_angle, 360)

        # Concatenate old points + new points
        self.points = np.vstack([self.points, points[1:]])

        return self

    def offset(self, offset: float | Callable[[float], float] = 0) -> Path:
        """Offsets Path so that it follows the Path centerline plus an offset.

        The offset can either be a fixed value, or a function
        of the form my_offset(t) where t goes from 0->1

        Args:
            offset: int or float, callable. Magnitude of the offset
        """
        if offset == 0:
            points = self.points
            start_angle = self.start_angle
            end_angle = self.end_angle
        elif callable(offset):
            # Compute lengths
            dx = np.diff(self.points[:, 0])
            dy = np.diff(self.points[:, 1])
            lengths = np.cumsum(np.sqrt((dx) ** 2 + (dy) ** 2))
            lengths = np.concatenate([[0], lengths])
            # Create list of offset points and perform offset
            points = self.centerpoint_offset_curve(
                self.points,
                offset_distance=offset(lengths / lengths[-1]),
                start_angle=self.start_angle,
                end_angle=self.end_angle,
            )
            # Numerically compute start and end angles
            tol = 1e-6
            ds = tol / lengths[-1]
            ny1 = offset(ds) - offset(0)
            start_angle = np.arctan2(-ny1, tol) / np.pi * 180 + self.start_angle
            ny2 = offset(1) - offset(1 - ds)
            end_angle = np.arctan2(-ny2, tol) / np.pi * 180 + self.end_angle
        else:
            points = self.centerpoint_offset_curve(
                self.points,
                offset_distance=offset,
                start_angle=self.start_angle,
                end_angle=self.end_angle,
            )
            start_angle = self.start_angle
            end_angle = self.end_angle

        self.points = points
        self.start_angle = start_angle
        self.end_angle = end_angle
        return self

    def centerpoint_offset_curve(
        self,
        points: npt.NDArray[np.floating[Any]],
        offset_distance: float | Sequence[float] | npt.NDArray[np.floating[Any]],
        start_angle: float | None = None,
        end_angle: float | None = None,
    ) -> npt.NDArray[np.floating[Any]]:
        """Creates a offset curve computing the centerpoint offset of x and y points.

        Args:
            points: array-like[N][2] The points to be offset.
            offset_distance: array-like[N] The distance to offset the points.
            start_angle: float or None The angle at the start of the path.
            end_angle: float or None The angle at the end of the path.

        """
        cos_mid, sin_mid, sin_half = _compute_offset_directions(points)
        return _offset_curve_from_directions(
            points,
            offset_distance,
            cos_mid,
            sin_mid,
            sin_half,
            start_angle=start_angle,
            end_angle=end_angle,
        )

    def _parametric_offset_curve(
        self,
        points: npt.NDArray[np.floating[Any]],
        offset_distance: npt.NDArray[np.floating[Any]],
        start_angle: float | None = None,
        end_angle: float | None = None,
    ) -> npt.NDArray[np.floating[Any]]:
        """Creates a parametric offset by using gradient of the supplied x and y points.

        Args:
            points: array-like[N][2] The points to be offset.
            offset_distance: array-like[N] The distance to offset the points.
            start_angle: float or None The angle at the start of the path.
            end_angle: float or None The angle at the end of the path.


        """
        x = points[:, 0]
        y = points[:, 1]
        dxdt = np.gradient(x)
        dydt = np.gradient(y)
        if start_angle is not None:
            dxdt[0] = np.cos(start_angle * np.pi / 180)
            dydt[0] = np.sin(start_angle * np.pi / 180)
        if end_angle is not None:
            dxdt[-1] = np.cos(end_angle * np.pi / 180)
            dydt[-1] = np.sin(end_angle * np.pi / 180)
        x_offset = x + offset_distance * dydt / np.sqrt(dxdt**2 + dydt**2)
        y_offset = y - offset_distance * dxdt / np.sqrt(dydt**2 + dxdt**2)
        return np.array([x_offset, y_offset]).T

    def length(self) -> float:
        """Return cumulative length."""
        x = self.points[:, 0]
        y = self.points[:, 1]
        dx: npt.NDArray[np.floating[Any]] = np.diff(x)
        dy: npt.NDArray[np.floating[Any]] = np.diff(y)
        return float(np.sum(np.hypot(dx, dy)))

    def curvature(
        self,
    ) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]:
        """Calculates Path curvature.

        The curvature is numerically computed so areas where the curvature
        jumps instantaneously (such as between an arc and a straight segment)
        will be slightly interpolated, and sudden changes in point density
        along the curve can cause discontinuities.

        Returns:
            s: array-like[N] The arc-length of the Path
            K: array-like[N] The curvature of the Path
        """
        x = self.points[:, 0]
        y = self.points[:, 1]
        dx = np.diff(x)
        dy = np.diff(y)
        ds = np.sqrt((dx) ** 2 + (dy) ** 2)
        s = np.cumsum(ds)
        theta = np.arctan2(dy, dx)

        # Fix discontinuities arising from np.arctan2
        dtheta = np.diff(theta)
        dtheta[np.where(dtheta > np.pi)] += -2 * np.pi
        dtheta[np.where(dtheta < -np.pi)] += 2 * np.pi
        theta = np.concatenate([[0], np.cumsum(dtheta)]) + theta[0]

        match len(ds):
            case 0 | 1:
                k = np.array([np.inf])
            case 2:
                k = np.nan_to_num(np.gradient(theta, s, edge_order=1), nan=np.inf)
            case _:
                k = np.gradient(theta, s, edge_order=2)

        return s, k

    def __hash__(self) -> int:
        """Computes a hash of the Path."""
        return self.hash_geometry()

    def __eq__(self, other: object) -> bool:
        """Check if two Path instances are equal."""
        if not isinstance(other, Path):
            return False
        return (
            np.array_equal(self.points, other.points)
            and self.start_angle == other.start_angle
            and self.end_angle == other.end_angle
        )

    def hash_geometry(self, precision: float = 1e-4) -> int:
        """Computes an SHA1 hash of the points in the Path and the start_angle and end_angle.

        Args:
            precision: Rounding precision for the the objects in the Component. For instance, \
                    a precision of 1e-2 will round a point at (0.124, 1.748) to (0.12, 1.75)

        Returns:
            str Hash result in the form of an SHA1 hex digest string.

            hash(
                hash(First layer information: [layer1, datatype1]),
                hash(Polygon 1 on layer 1 points: [(x1,y1),(x2,y2),(x3,y3)] ),
                hash(Polygon 2 on layer 1 points: [(x1,y1),(x2,y2),(x3,y3),(x4,y4)] ),
                hash(Polygon 3 on layer 1 points: [(x1,y1),(x2,y2),(x3,y3)] ),
                hash(Second layer information: [layer2, datatype2]),
                hash(Polygon 1 on layer 2 points: [(x1,y1),(x2,y2),(x3,y3),(x4,y4)] ),
                hash(Polygon 2 on layer 2 points: [(x1,y1),(x2,y2),(x3,y3)] ),
            )
        """
        magic_offset = 0.17048614

        # Create a SHA1 hash object
        final_hash = hashlib.sha1()

        # Adjust points by precision and add the magic offset, then convert to bytes
        adjusted_points = (
            ((self.points / precision) + magic_offset).round().astype(np.int64)
        )
        final_hash.update(adjusted_points.tobytes())

        # Adjust angles by precision, round and convert to bytes
        adjusted_angles = np.array([self.start_angle, self.end_angle])
        adjusted_angles = (
            ((adjusted_angles / precision) + magic_offset).round().astype(np.int64)
        )
        final_hash.update(adjusted_angles.tobytes())
        hash_bytes = final_hash.digest()
        return int.from_bytes(hash_bytes, byteorder="big")

    def plot(self) -> None:
        """Plot path in matplotlib.

        Example:
            ```python
            import gdsfactory as gf

            p = gf.path.euler(radius=10)
            p.plot()
            ```
        """
        import matplotlib.pyplot as plt

        plt.plot(self.points[:, 0], self.points[:, 1])
        plt.axis("equal")
        plt.grid(True)
        plt.show()

    @overload
    def extrude(
        self,
        cross_section: CrossSectionSpec | None = None,
        layer: LayerSpec | None = None,
        width: float | None = None,
        simplify: float | dict[int, float] | None = None,
        all_angle: Literal[False] = False,
        *,
        add_bbox: bool | None = None,
        **kwargs: Any,
    ) -> Component: ...

    @overload
    def extrude(
        self,
        cross_section: CrossSectionSpec | None = None,
        layer: LayerSpec | None = None,
        width: float | None = None,
        simplify: float | dict[int, float] | None = None,
        all_angle: Literal[True] = True,
        *,
        add_bbox: bool | None = None,
        **kwargs: Any,
    ) -> ComponentAllAngle: ...

    @overload
    def extrude(
        self,
        cross_section: CrossSectionSpec | None = None,
        layer: LayerSpec | None = None,
        width: float | None = None,
        simplify: float | dict[int, float] | None = None,
        all_angle: bool = True,
        *,
        add_bbox: bool | None = None,
        **kwargs: Any,
    ) -> AnyComponent: ...

    def extrude(
        self,
        cross_section: CrossSectionSpec | None = None,
        layer: LayerSpec | None = None,
        width: float | None = None,
        simplify: float | dict[int, float] | None = None,
        all_angle: bool = False,
        *,
        add_bbox: bool | None = None,
        **kwargs: Any,
    ) -> AnyComponent:
        """Returns Component by extruding a Path with a CrossSection.

        A path can be extruded using any CrossSection returning a Component
        The CrossSection defines the layer numbers, widths and offsets.

        Args:
            cross_section: to extrude.
            layer: optional layer.
            width: optional width in um.
            simplify: Tolerance value for the simplification algorithm. \
                    All points that can be removed without changing the resulting polygon\
                    by more than the value listed here will be removed. \
                    Defaults to the cross section's setting.

            all_angle: if True, the bend is drawn with a single euler curve.
            add_bbox: draw the cross section's bbox layers around the extruded
                geometry. Defaults to the cross section's setting, else False.
            **kwargs: extrusion controls such as ports, width functions, and insets.

        Example:
            ```python
            import gdsfactory as gf

            p = gf.path.euler(radius=10)
            c = p.extrude(layer=(1, 0), width=0.5)
            c.plot()
            ```
        """
        return extrude(
            p=self,
            cross_section=cross_section,
            layer=layer,
            width=width,
            simplify=simplify,
            all_angle=all_angle,
            add_bbox=add_bbox,
            **kwargs,
        )

    @overload
    def extrude_transition(
        self,
        transition: Transition | TransitionAsymmetric,
        all_angle: Literal[False] = False,
    ) -> Component: ...

    @overload
    def extrude_transition(
        self,
        transition: Transition | TransitionAsymmetric,
        all_angle: Literal[True] = True,
    ) -> ComponentAllAngle: ...

    @overload
    def extrude_transition(
        self,
        transition: Transition | TransitionAsymmetric,
        all_angle: bool = True,
    ) -> AnyComponent: ...

    def extrude_transition(
        self,
        transition: Transition | TransitionAsymmetric,
        all_angle: bool = False,
        **kwargs: Any,
    ) -> AnyComponent:
        """Extrudes a path along a transition.

        Allows different transition methods for the upper and lower edges.

        Args:
            transition: Transition or TransitionAsymmetric object describing the
                cross-sections and default transition types.
            all_angle: if True, returns a ComponentAllAngle.
            **kwargs: transition extrusion controls such as section_pairs and ports.

        Returns:
            AnyComponent: The extruded component with the specified transition methods
                for each edge.
        """
        return extrude_transition(
            p=self, transition=transition, all_angle=all_angle, **kwargs
        )

    def copy(self) -> Path:
        """Returns a copy of the Path."""
        p = Path()
        p.info = self.info.copy()
        p.points = np.array(self.points)
        p.start_angle = self.start_angle
        p.end_angle = self.end_angle
        return p

    def mirror(
        self, p1: tuple[float, float] = (0, 1), p2: tuple[float, float] = (0, 0)
    ) -> Path:
        """Mirrors the Path across the line formed between the two specified points.

        ``points`` may be input as either single points [1,2]
        or array-like[N][2], and will return in kind.

        Args:
            p1: First point of the line.
            p2: Second point of the line.
        """
        self.points = reflect_points(self.points, p1, p2)
        angle = np.arctan2((p2[1] - p1[1]), (p2[0] - p1[0])) * 180 / np.pi
        if self.start_angle is not None:
            self.start_angle = mod(2 * angle - self.start_angle, 360)
        if self.end_angle is not None:
            self.end_angle = mod(2 * angle - self.end_angle, 360)
        return self

    def invert(self) -> Path:
        """Inverts the Path by reversing the order of its points.

        The shape of the path is unchanged, but its start becomes its end and vice versa.
        """
        self.points = self.points[::-1]
        self.start_angle, self.end_angle = (
            mod(self.end_angle + 180, 360),
            mod(self.start_angle + 180, 360),
        )
        return self


PathFactory = Callable[..., Path]
T = TypeVar("T", float, npt.NDArray[np.floating[Any]])


def _sinusoidal_transition(y1: float, y2: float) -> Callable[[T], T]:
    dy = y2 - y1

    def sine(t: T) -> T:
        return cast(
            T,
            np.add(
                y1, np.multiply(np.subtract(1, np.cos(np.multiply(np.pi, t))), dy / 2)
            ),
        )

    return sine


def _parabolic_transition(y1: float, y2: float) -> Callable[[T], T]:
    dy = y2 - y1

    def parabolic(t: T) -> T:
        return cast(T, np.add(y1, np.multiply(np.sqrt(t), dy)))

    return parabolic


def _linear_transition(y1: float, y2: float) -> Callable[[T], T]:
    dy = y2 - y1

    def linear(t: T) -> T:
        return cast(T, np.add(y1, np.multiply(t, dy)))

    return linear


def transition_exponential(
    y1: float, y2: float, exp: float = 0.5
) -> Callable[[npt.NDArray[np.floating[Any]]], npt.NDArray[np.floating[Any]]]:
    """Returns the function for an exponential transition.

    Args:
        y1: start width in um.
        y2: end width in um.
        exp: exponent.

    """
    return lambda t: y1 + (y2 - y1) * t**exp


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


def transition_adiabatic(
    w1: float,
    w2: float,
    neff_w: Callable[[float], float],
    wavelength: float = 1.55,
    alpha: float = 1,
    max_length: float = 200,
    num_points_ODE: int = 2000,
) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]:
    """Returns the points for an optimal adiabatic transition for well-guided modes.

    Args:
        w1: start width in um.
        w2: end width in um.
        neff_w: a callable that returns the effective index as a function of width. \
                By default, use a compact model of neff(y) for fundamental 1550 nm TE \
                mode of 220nm-thick core with 3.45 index, fully clad with 1.44 index.\
                Many coefficients are needed to capture the behaviour.
        wavelength: wavelength, in same units as widths.
        alpha: parameter that scales the rate of width change
            - closer to 0 means longer and more adiabatic;
            - 1 is the intuitive limit beyond which higher order modes are excited;
            - [2] reports good performance up to 1.4 for fundamental TE in SOI (for multiple core thicknesses)
        max_length: maximum length in um.
        num_points_ODE: number of samplings points for the ODE solve.

    References:
        [1] Burns, W. K., et al. "Optical waveguide parabolic coupling horns."
            Appl. Phys. Lett., vol. 30, no. 1, 1 Jan. 1977, pp. 28-30, doi:10.1063/1.89199.
        [2] Fu, Yunfei, et al. "Efficient adiabatic silicon-on-insulator waveguide taper."
            Photonics Res., vol. 2, no. 3, 1 June 2014, pp. A41-A44, doi:10.1364/PRJ.2.000A41.
    """
    from scipy.integrate import odeint

    # Define ODE
    def dWdx(
        w: float,
        x: float,
        neff_w: Callable[[float], float],
        wavelength: float,
        alpha: float,
    ) -> float:
        return alpha * wavelength / (neff_w(w) * w)

    # Parse input
    if w2 < w1:
        wmin = w2
        wmax = w1
        order = -1
    else:
        wmin = w1
        wmax = w2
        order = 1

    # Solve ODE
    x = np.linspace(0, max_length, num_points_ODE)

    sol = odeint(dWdx, wmin, x, args=(neff_w, wavelength, alpha))

    # Extract optimal curve
    xs = x[np.where(sol[:, 0] < wmax)]
    ws = sol[:, 0][np.where(sol[:, 0] < wmax)]

    return xs, ws[::order]


UnpairedModes = Literal["drop", "tip", "error"]
TipWidth = float | dict[str, float] | dict[LayerSpec, float] | None


def _check_transition(
    name: str,
    x1: CrossSection,
    x2: CrossSection,
    unpaired: UnpairedModes,
    tip_width: TipWidth,
) -> None:
    from gdsfactory.pdk import get_layer

    if unpaired not in ("drop", "tip", "error"):
        raise ValueError(
            f"{name}() unpaired must be 'drop', 'tip' or 'error', got {unpaired!r}"
        )
    if tip_width is not None:
        widths = tip_width.values() if isinstance(tip_width, dict) else [tip_width]
        if any(w < 0 for w in widths):
            raise ValueError(f"{name}() tip_width must be >= 0, got {tip_width!r}")
    if unpaired == "tip":
        if tip_width is None:
            raise ValueError(f"{name}() unpaired='tip' requires tip_width")
        return
    layers1 = {get_layer(section.layer) for section in x1.get_sections()}
    layers2 = {get_layer(section.layer) for section in x2.get_sections()}
    layers1.add(get_layer(x1.layer))
    layers2.add(get_layer(x2.layer))
    if not layers1.intersection(layers2):
        raise ValueError(
            f"{name}() found no common layers X1 {layers1} and X2 {layers2}. "
            "Use unpaired='tip' with tip_width to taper strips that exist in only "
            "one cross-section."
        )


def transition(
    cross_section1: CrossSectionSpec,
    cross_section2: CrossSectionSpec,
    width_type: WidthTypes | Callable[[float, float, float], float] = "sine",
    offset_type: WidthTypes | Callable[[float, float, float], float] = "sine",
    unpaired: UnpairedModes = "drop",
    tip_width: TipWidth = None,
) -> Transition:
    """Returns a smoothly-transitioning between two CrossSections.

    Strips are paired by layer (see ``extrude_transition``).
    A strip without a partner on the same layer is handled by ``unpaired``:

    - ``'drop'``: omit it and warn (default, backward compatible).
    - ``'tip'``: a strip that exists only in ``cross_section1`` tapers to a tip of
      ``tip_width`` at the end; a strip only in ``cross_section2`` grows from a
      tip at the start. Main strips on different layers (for example silicon
      to silicon nitride) are handled the same way.
    - ``'error'``: raise ``ValueError``.

    Args:
        cross_section1: First CrossSection.
        cross_section2: Second CrossSection.
        width_type: 'sine', 'parabolic', 'linear' or Callable. type of width transition used \
                if any widths are different between the two input CrossSections.
        offset_type: 'sine', 'parabolic', 'linear' or Callable. type of width transition used \
                if any widths are different between the two input CrossSections. \
        unpaired: 'drop', 'tip' or 'error'. How to handle strips with no partner \
                on the same layer in the other cross-section.
        tip_width: tip width in um for unpaired strips when ``unpaired='tip'``. \
                A float for every layer, or a mapping from layer to width.
    """
    from gdsfactory.pdk import get_cross_section

    X1 = get_cross_section(cross_section1)
    X2 = get_cross_section(cross_section2)
    _check_transition("transition", X1, X2, unpaired, tip_width)

    return Transition(
        cross_section1=X1,
        cross_section2=X2,
        width_type=width_type,
        offset_type=offset_type,
        unpaired=unpaired,
        tip_width=tip_width,
    )


def transition_asymmetric(
    cross_section1: CrossSectionSpec,
    cross_section2: CrossSectionSpec,
    width_type1: WidthTypes | Callable[[float, float, float], float] = "sine",
    width_type2: WidthTypes | Callable[[float, float, float], float] = "sine",
    offset_type1: WidthTypes | Callable[[float, float, float], float] = "sine",
    offset_type2: WidthTypes | Callable[[float, float, float], float] = "sine",
    unpaired: UnpairedModes = "drop",
    tip_width: TipWidth = None,
) -> TransitionAsymmetric:
    """Returns a smoothly-transitioning object between two CrossSections with asymmetric transitions.

    Args:
        cross_section1: First CrossSection.
        cross_section2: Second CrossSection.
        width_type1: transition type for lower edge width.
        width_type2: transition type for upper edge width.
        offset_type1: transition type for lower edge offset.
        offset_type2: transition type for upper edge offset.
        unpaired: 'drop', 'tip' or 'error'. How to handle strips with no partner \
                on the same layer in the other cross-section (see ``transition``).
        tip_width: tip width in um for unpaired strips when ``unpaired='tip'``.
    """
    from gdsfactory.pdk import get_cross_section

    X1 = get_cross_section(cross_section1)
    X2 = get_cross_section(cross_section2)
    _check_transition("transition_asymmetric", X1, X2, unpaired, tip_width)

    return TransitionAsymmetric(
        cross_section1=X1,
        cross_section2=X2,
        width_type1=width_type1,
        width_type2=width_type2,
        offset_type1=offset_type1,
        offset_type2=offset_type2,
        unpaired=unpaired,
        tip_width=tip_width,
    )


@cell(check_instances=CheckInstances.IGNORE)
def along_path(
    p: Path,
    component: ComponentSpec,
    spacing: float,
    padding: float,
) -> Component:
    """Returns Component containing many copies of `component` along `p`.

    Places as many copies of `component` along each segment of `p` as possible
    under the given constraints. `spacing` is always followed precisely, but
    actual `padding` may exceed the provided value to place components evenly.

    Args:
        p: Path to place components along.
        component: Component to repeat along the path. The unrotated version of \
                this object should be oriented for placement on a horizontal line.
        spacing: distance between component placements.
        padding: minimum distance from the path start to the first component.
    """
    from gdsfactory.pdk import get_component

    component = get_component(component)

    length = p.length()
    number = (length - 2 * padding) // spacing + 1

    c = Component()

    cum_dist = 0.0
    next_component = (length - (number - 1) * spacing) / 2
    stop = length - next_component

    # Prepare in advance the rotation angle for each segment
    angle_list = [
        np.rad2deg(
            np.arctan2(
                (p.points[i + 1] - p.points[i])[1], (p.points[i + 1] - p.points[i])[0]
            )
        )
        for i in range(len(p.points) - 1)
    ]

    for i, start_pt in enumerate(p.points[:-1]):
        end_pt = p.points[i + 1]
        segment_vector = end_pt - start_pt
        segment_length = float(np.linalg.norm(segment_vector))
        unit_vector = segment_vector / segment_length

        # Get the pre-calculated angle for this segment
        angle = angle_list[i]

        while next_component <= cum_dist + segment_length and next_component <= stop:
            added_dist = next_component - cum_dist
            offset = added_dist * unit_vector
            component_ref = c << component
            component_ref.rotate(angle).move(start_pt + offset)
            next_component += spacing
        cum_dist += segment_length

    return c


def _path_with_insets(p: Path, insets: tuple[float, float]) -> Path:
    """Trim a path by arc length, retaining its interior vertices."""
    points = p.points
    lengths = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    )
    start, stop = insets[0], lengths[-1] - insets[1]
    if start < 0 or stop > lengths[-1] or start >= stop:
        raise ValueError("Insets must leave a nonempty interval inside the path")
    endpoints = np.array(
        [[np.interp(t, lengths, points[:, j]) for j in (0, 1)] for t in (start, stop)]
    )
    return Path(
        np.vstack(
            (endpoints[0], points[(lengths > start) & (lengths < stop)], endpoints[1])
        ),
        start_angle=p.start_angle if insets[0] == 0 else None,
        end_angle=p.end_angle if insets[1] == 0 else None,
    )


class _ExtrudeSettings(NamedTuple):
    ports: dict[int, tuple[str | None, str | None, str]]
    insets: dict[int, tuple[float, float]]
    simplify: float | dict[int, float] | None
    hidden: Collection[int]
    add_bbox: bool


def _extrude_settings(
    xs: CrossSection,
    ports: dict[int, tuple[str | None, str | None, str]] | None,
    insets: dict[int, tuple[float, float]] | None,
    simplify: float | dict[int, float] | None,
    hidden: Collection[int] | None,
    add_bbox: bool | None,
) -> _ExtrudeSettings:
    """Fill unset extrusion settings from the profile's config, then defaults.

    Ports without a setting follow the PDK's port conventions.
    """
    from gdsfactory.cross_section.utils import default_extrude_ports

    config = xs.kcl.get_extrude_config(xs) or kf.ExtrudeConfig()
    to_um = xs.kcl.to_um
    if ports is None:
        ports = config.ports if config.ports is not None else default_extrude_ports(xs)
    if insets is None:
        insets = {i: (to_um(a), to_um(b)) for i, (a, b) in config.insets.items()}
    if simplify is None and config.simplify is not None:
        simplify = (
            {i: to_um(t) for i, t in config.simplify.items()}
            if isinstance(config.simplify, dict)
            else to_um(config.simplify)
        )
    return _ExtrudeSettings(
        ports=ports,
        insets=insets,
        simplify=simplify,
        hidden=config.hidden if hidden is None else hidden,
        add_bbox=config.add_bbox if add_bbox is None else add_bbox,
    )


def _add_section_port(
    c: AnyComponent,
    name: str | None,
    port_type: str,
    xs: CrossSection,
    index: int,
    points1: npt.NDArray[np.floating[Any]],
    points2: npt.NDArray[np.floating[Any]],
    end: int,
    angle: float,
) -> None:
    """Attach the whole main profile or a recentered auxiliary strip to a port."""
    if not name:
        return
    from gdsfactory.cross_section.utils import section_cross_section

    a, b = points1[end], points2[end]
    center = (a + b) / 2
    width = float(np.linalg.norm(a - b))
    section = xs.get_sections()[index]
    if index == 0:
        profile = xs
        offset = (section.section_min + section.section_max) / 2
        # Profile bounds are measured in the transverse frame, not at the core midpoint.
        normal = (a - b) / width
        center = center - offset * normal
    else:
        span = c.kcl.to_dbu(width)
        profile, origin = section_cross_section(
            kf.DCrossSectionLayer(
                layer=section.layer, section_min=0, section_max=c.kcl.to_um(span)
            ),
            c.kcl,
        )
        center = center + (a - b) / width * (origin - c.kcl.to_um(span) / 2)
    port = c.add_port(
        name=name,
        center=center,
        orientation=angle,
        port_type=port_type,
        cross_section=profile,
    )
    if end == 0 and isinstance(profile, kf.DAsymmetricCrossSection):
        port.mirror = True


def extrude(
    p: Path,
    cross_section: CrossSectionSpec | None = None,
    layer: LayerSpec | None = None,
    width: float | None = None,
    simplify: float | dict[int, float] | None = None,
    all_angle: bool = False,
    *,
    add_bbox: bool | None = None,
    ports: dict[int, tuple[str | None, str | None, str]] | None = None,
    width_function: Callable | dict[int, Callable] | None = None,
    offset_function: Callable | dict[int, Callable] | None = None,
    insets: dict[int, tuple[float, float]] | None = None,
    hidden: Collection[int] | None = None,
) -> AnyComponent:
    """Extrude a transverse profile along a path.

    Options keyed by section index refer to get_sections() (main strip first).
    A single width/offset function applies to the main strip; a mapping selects
    individual strips. ``ports={}`` suppresses ports; other maps specify
    ``index: (start_name, end_name, port_type)``.

    ``ports``, ``insets``, ``simplify``, ``hidden`` and ``add_bbox`` default to
    the cross section's extrusion settings (see ``cross_section()``). A setting
    passed here replaces the cross section's setting as a whole for this
    extrusion. Ports without a setting follow the PDK's port conventions.

    ``add_bbox=True`` draws ``xs.bbox_sections`` around the bounding box of all
    emitted geometry, after insets, hidden strips, and width/offset functions.
    Each offset is in micrometers and uses the same unpadded bounding box.
    Defaults to False; the bbox metadata on port cross sections is unaffected.
    """
    from gdsfactory.cross_section.utils import cross_section as make_cross_section
    from gdsfactory.cross_section.utils import get_port_cross_section, with_width

    if (cross_section is None) == (layer is None):
        raise ValueError("Provide exactly one of 'cross_section' or 'layer'")
    if layer is not None and width is None:
        raise ValueError("When providing 'layer', 'width' must also be provided")
    if cross_section is not None:
        xs = gf.get_cross_section(cross_section)
    else:
        assert layer is not None and width is not None
        xs = get_port_cross_section(width, layer, kf.kcl)
    if width is not None:
        xs = with_width(xs, width)
    c = ComponentAllAngle() if all_angle else Component()
    selected_ports, insets, simplify, hidden, add_bbox = _extrude_settings(
        xs, ports, insets, simplify, hidden, add_bbox
    )
    widths = {0: width_function} if callable(width_function) else width_function or {}
    offsets = (
        {0: offset_function} if callable(offset_function) else offset_function or {}
    )
    dynamic_main_ports = bool(widths or offsets) and 0 in selected_ports
    endpoint_sections = [[], []]
    port_geometry = []
    bbox = kdb.Box()
    for i, section in enumerate(xs.get_sections()):
        tolerance = simplify.get(i) if isinstance(simplify, dict) else simplify
        path = _path_with_insets(p, insets[i]) if i in insets else p
        lengths = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(path.points, axis=0), axis=1)))
        )
        t = lengths / lengths[-1] if lengths[-1] else lengths
        w = widths[i](t) if i in widths else section.width
        offset = (
            offsets[i](t)
            if i in offsets
            else (section.section_min + section.section_max) / 2
        )
        if dynamic_main_ports:
            lo = np.broadcast_to(offset - w / 2, t.shape)
            hi = np.broadcast_to(offset + w / 2, t.shape)
            for endpoint, index in enumerate((0, -1)):
                endpoint_sections[endpoint].append(
                    (section.layer, lo[index], hi[index])
                )
        points1, points2 = _apply_offsets(
            path.points,
            offset + w / 2,
            offset - w / 2,
            *_compute_offset_directions(path.points),
            start_angle=path.start_angle,
            end_angle=path.end_angle,
        )
        if i not in hidden and path.length() > 1e-3:
            upper = (
                _simplify(points1, tolerance=tolerance)
                if tolerance is not None
                else points1
            )
            lower = (
                _simplify(points2, tolerance=tolerance)
                if tolerance is not None
                else points2
            )
            shape = c.add_polygon(
                np.concatenate((upper, lower[::-1])), layer=section.layer
            )
            if not all_angle:
                bbox += shape.bbox()
        if i in selected_ports:
            port_geometry.append((i, path, points1, points2))
    profiles = (
        [
            make_cross_section(
                width=None,
                sections=sections,
                bbox_layers=list(xs.bbox_sections),
                bbox_offsets=list(xs.bbox_sections.values()),
                radius=xs.radius,
                radius_min=xs.radius_min,
                kcl=xs.kcl,
            )
            if selected_ports[0][endpoint]
            else xs
            for endpoint, sections in enumerate(endpoint_sections)
        ]
        if dynamic_main_ports
        else [xs, xs]
    )
    for i, path, points1, points2 in port_geometry:
        start, end, port_type = selected_ports[i]
        _add_section_port(
            c,
            start,
            port_type,
            profiles[0] if i == 0 else xs,
            i,
            points1,
            points2,
            0,
            (path.start_angle + 180) % 360,
        )
        _add_section_port(
            c,
            end,
            port_type,
            profiles[1] if i == 0 else xs,
            i,
            points1,
            points2,
            -1,
            path.end_angle,
        )
    if add_bbox:
        if all_angle:
            xs.add_bbox(c)
        else:
            xs.add_bbox(c, bbox)
    c.info["length"] = p.length()
    return c


def _transition_pairs(
    s1: Sequence[Any], s2: Sequence[Any], legacy_main: bool
) -> list[tuple[int, int]]:
    """Pair strips by layer in signed-bound order.

    With ``legacy_main`` the main strips are always paired, even on different
    layers, and only auxiliary strips are matched by layer. Otherwise the main
    strips take part in the layer matching like any other strip.
    """
    if legacy_main:
        pairs = [(0, 0)]
        first = 1
    else:
        pairs = []
        first = 0
    for layer in dict.fromkeys(s.layer for s in s1[first:]):
        pairs.extend(
            zip(
                [i for i, s in enumerate(s1) if i >= first and s.layer == layer],
                [j for j, s in enumerate(s2) if j >= first and s.layer == layer],
                strict=False,
            )
        )
    return pairs


def _layer_label(layer: Any) -> str:
    try:
        return f"{gf.get_layer_name(layer)} {gf.get_layer_tuple(layer)}"
    except Exception:
        return str(layer)


def extrude_transition(
    p: Path,
    transition: Transition | TransitionAsymmetric,
    all_angle: bool = False,
    *,
    ports: dict[int, tuple[str | None, str | None, str]] | None = None,
    section_pairs: Sequence[tuple[int, int]] | None = None,
    skip_transition: Sequence[int] = (),
    skip_transition2: Sequence[int] = (),
    hidden: Collection[int] | None = None,
    simplify: float | dict[int, float] | None = None,
) -> AnyComponent:
    """Extrude paired strips, matching the main strips and auxiliary strips by layer.

    Multiple strips on a layer pair in signed-bound order. ``section_pairs``
    makes other pairings explicit. ``skip_transition`` (indices of the first
    cross section) and ``skip_transition2`` (indices of the second cross section)
    omit strips. In ``'drop'`` mode the main pair is skipped only through
    ``skip_transition``, as before, so excluding the layer of the second main
    strip keeps the ports.

    Strips left without a partner follow ``transition.unpaired``:

    - ``'drop'``: omitted. A warning lists dropped auxiliary strips unless
      ``section_pairs`` is given. The main strips are always paired, as before;
      main strips on different layers (for example intent layers) are not drawn
      but still get their ports.
    - ``'tip'``: a strip of the first cross section tapers to a tip of
      ``transition.tip_width`` at the end; a strip of the second cross section
      grows from a tip at the start. Main strips are matched by layer like
      auxiliary strips, so main strips on different layers both get tips.
    - ``'error'``: raise ``ValueError``.

    ``ports``, ``hidden`` and ``simplify`` are keyed by the strip indices of the
    first cross section and default to its extrusion settings. A pair uses the
    entry of its first-cross-section strip, and an explicit ``ports`` entry
    names both ends. With ``'tip'`` and ``'error'``, when ``ports`` is not
    given, ports at the end come from the second cross section's settings.

    Strips that exist only in the second cross section use its own ``hidden``
    and ``simplify`` settings, with two exceptions. An explicit ``ports``
    replaces all the ports: entry 0 names both ends of the main strips, even
    when they are on different layers, and the other strips of the second
    cross section get no ports. A scalar ``simplify`` applies to every strip.
    """
    from gdsfactory.pdk import get_layer

    if not isinstance(transition, Transition | TransitionAsymmetric):
        raise TypeError("Expected Transition or TransitionAsymmetric")
    mode = transition.unpaired
    x1 = gf.get_cross_section(transition.cross_section1)
    x2 = gf.get_cross_section(transition.cross_section2)
    s1, s2 = x1.get_sections(), x2.get_sections()
    if section_pairs is None:
        pairs = _transition_pairs(s1, s2, legacy_main=mode == "drop")
    else:
        pairs = list(section_pairs)

    paired1 = {i for i, _ in pairs}
    paired2 = {j for _, j in pairs}
    skipped1, skipped2 = set(skip_transition), set(skip_transition2)
    unpaired1 = [i for i in range(len(s1)) if i not in paired1 | skipped1]
    unpaired2 = [j for j in range(len(s2)) if j not in paired2 | skipped2]

    if unpaired1 or unpaired2:
        layers1 = [_layer_label(s1[i].layer) for i in unpaired1]
        layers2 = [_layer_label(s2[j].layer) for j in unpaired2]
        message = (
            "extrude_transition() found strips with no partner on the same layer: "
            f"cross_section1 {layers1}, cross_section2 {layers2}."
        )
        if mode == "error":
            raise ValueError(message)
        if mode == "drop" and section_pairs is None:
            warnings.warn(
                f"{message} They are dropped. Use unpaired='tip' with tip_width "
                "to taper them, or skip_transition to omit them explicitly.",
                stacklevel=3,
            )
    if not pairs and mode != "tip":
        raise ValueError("transition() found no common layers")

    tip_width = transition.tip_width

    def get_tip_width(layer: Any) -> float:
        if isinstance(tip_width, dict):
            for key, value in tip_width.items():
                if get_layer(key) == get_layer(layer):
                    return float(value)
            raise ValueError(
                f"tip_width has no entry for unpaired layer {_layer_label(layer)}"
            )
        if tip_width is None:
            raise ValueError("unpaired='tip' requires tip_width")
        return float(tip_width)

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
    directions = _compute_offset_directions(p.points)

    def interpolate(
        kind: WidthTypes | Callable, a: float, b: float
    ) -> npt.NDArray[np.float64]:
        if callable(kind):
            return kind(t, a, b)
        return {
            "linear": _linear_transition,
            "sine": _sinusoidal_transition,
            "parabolic": _parabolic_transition,
        }[kind](a, b)(t)

    def center(section: Any) -> float:
        return float((section.section_min + section.section_max) / 2)

    def strip(
        o1: float, o2: float, w1: float, w2: float
    ) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]:
        upper = interpolate(ot1, o1, o2) + interpolate(wt1, w1, w2) / 2
        lower = interpolate(ot2, o1, o2) - interpolate(wt2, w1, w2) / 2
        return _apply_offsets(
            p.points,
            upper,
            lower,
            *directions,
            start_angle=p.start_angle,
            end_angle=p.end_angle,
        )

    def draw(
        points1: npt.NDArray[np.floating[Any]],
        points2: npt.NDArray[np.floating[Any]],
        layer: Any,
        tolerance: float | None,
    ) -> None:
        if p.length() <= 1e-3:
            return
        if tolerance is not None:
            points1 = _simplify(points1, tolerance=tolerance)
            points2 = _simplify(points2, tolerance=tolerance)
        c.add_polygon(np.concatenate((points1, points2[::-1])), layer=layer)

    def tolerance_of(simp: float | dict[int, float] | None, i: int) -> float | None:
        return simp.get(i) if isinstance(simp, dict) else simp

    selected_ports, _, simplify1, hidden1, _ = _extrude_settings(
        x1, ports, None, simplify, hidden, None
    )
    c = ComponentAllAngle() if all_angle else Component()
    legacy = mode == "drop"
    # Explicit settings are keyed by cross_section1. Strips of cross_section2
    # without a partner use cross_section2's own settings, except that an
    # explicit ports entry 0 names both ends of the main strips, explicit ports
    # replace the default ports, and a scalar simplify applies to every strip.
    selected_ports2, _, simplify2, hidden2, _ = _extrude_settings(
        x2, None, None, None, None, None
    )
    if ports is not None:
        selected_ports2 = {0: ports[0]} if 0 in ports else {}
    if simplify is not None and not isinstance(simplify, dict):
        simplify2 = simplify
    # A pair takes both port names from its cross_section1 entry in drop mode
    # (as before) and whenever ports are given explicitly.
    end_ports_from_x1 = legacy or ports is not None
    start_angle = (p.start_angle + 180) % 360

    for i, j in pairs:
        # In drop mode the main strips are always paired, even on different
        # layers, so only skip_transition can skip them (as before).
        if i in skipped1 or (j in skipped2 and not (legacy and i == j == 0)):
            continue
        a, b = s1[i], s2[j]
        points1, points2 = strip(center(a), center(b), a.width, b.width)
        if i not in hidden1 and a.layer == b.layer:
            draw(points1, points2, a.layer, tolerance_of(simplify1, i))
        if i in selected_ports:
            start, end, port_type = selected_ports[i]
            _add_section_port(
                c, start, port_type, x1, i, points1, points2, 0, start_angle
            )
            if end_ports_from_x1:
                _add_section_port(
                    c, end, port_type, x2, j, points1, points2, -1, p.end_angle
                )
        if not end_ports_from_x1 and j in selected_ports2:
            _, end, port_type = selected_ports2[j]
            _add_section_port(
                c, end, port_type, x2, j, points1, points2, -1, p.end_angle
            )

    if mode == "tip":
        for i in unpaired1:
            a = s1[i]
            o = center(a)
            points1, points2 = strip(o, o, a.width, get_tip_width(a.layer))
            if i not in hidden1:
                draw(points1, points2, a.layer, tolerance_of(simplify1, i))
            if i in selected_ports:
                start, _, port_type = selected_ports[i]
                _add_section_port(
                    c, start, port_type, x1, i, points1, points2, 0, start_angle
                )
        for j in unpaired2:
            b = s2[j]
            o = center(b)
            points1, points2 = strip(o, o, get_tip_width(b.layer), b.width)
            if j not in hidden2:
                draw(points1, points2, b.layer, tolerance_of(simplify2, j))
            if j in selected_ports2:
                _, end, port_type = selected_ports2[j]
                _add_section_port(
                    c, end, port_type, x2, j, points1, points2, -1, p.end_angle
                )
    c.info["length"] = p.length()
    return c


def _compute_offset_directions(
    points: npt.NDArray[np.floating[Any]],
) -> tuple[
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
]:
    """Pre-compute direction vectors for centerpoint offset curves.

    Returns (cos_theta_mid, sin_theta_mid, sin_half_dtheta_int).
    """
    dx = np.diff(points[:, 0])
    dy = np.diff(points[:, 1])
    theta = np.unwrap(np.arctan2(dy, dx))
    theta = np.concatenate([theta[:1], theta, theta[-1:]])
    theta_mid = (np.pi + theta[1:] + theta[:-1]) / 2
    dtheta_int = np.pi + theta[:-1] - theta[1:]
    sin_half = np.sin(dtheta_int / 2)
    return np.cos(theta_mid), np.sin(theta_mid), sin_half


def _offset_curve_from_directions(
    points: npt.NDArray[np.floating[Any]],
    offset_distance: float | Sequence[float] | npt.NDArray[np.floating[Any]],
    cos_theta_mid: npt.NDArray[np.floating[Any]],
    sin_theta_mid: npt.NDArray[np.floating[Any]],
    sin_half_dtheta_int: npt.NDArray[np.floating[Any]],
    start_angle: float | None = None,
    end_angle: float | None = None,
) -> npt.NDArray[np.floating[Any]]:
    """Single offset curve from pre-computed direction vectors.

    Equivalent to calling ``centerpoint_offset_curve`` but avoids
    recomputing the direction trig.
    """
    new_points = points.copy()
    offset_array = offset_distance / sin_half_dtheta_int

    new_points[:, 0] -= offset_array * cos_theta_mid
    new_points[:, 1] -= offset_array * sin_theta_mid

    if start_angle is not None:
        sa = start_angle * np.pi / 180
        sin_sa, cos_sa = np.sin(sa), np.cos(sa)
        new_points[0, :] = points[0, :] + (
            sin_sa * offset_array[0],
            -cos_sa * offset_array[0],
        )

    if end_angle is not None:
        ea = end_angle * np.pi / 180
        sin_ea, cos_ea = np.sin(ea), np.cos(ea)
        new_points[-1, :] = points[-1, :] + (
            sin_ea * offset_array[-1],
            -cos_ea * offset_array[-1],
        )

    return new_points


def _apply_offsets(
    points: npt.NDArray[np.floating[Any]],
    offset_distance1: float | Sequence[float] | npt.NDArray[np.floating[Any]],
    offset_distance2: float | Sequence[float] | npt.NDArray[np.floating[Any]],
    cos_theta_mid: npt.NDArray[np.floating[Any]],
    sin_theta_mid: npt.NDArray[np.floating[Any]],
    sin_half_dtheta_int: npt.NDArray[np.floating[Any]],
    start_angle: float | None = None,
    end_angle: float | None = None,
) -> tuple[
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
]:
    return (
        _offset_curve_from_directions(
            points,
            offset_distance1,
            cos_theta_mid,
            sin_theta_mid,
            sin_half_dtheta_int,
            start_angle=start_angle,
            end_angle=end_angle,
        ),
        _offset_curve_from_directions(
            points,
            offset_distance2,
            cos_theta_mid,
            sin_theta_mid,
            sin_half_dtheta_int,
            start_angle=start_angle,
            end_angle=end_angle,
        ),
    )


def _rotated_delta(
    point: npt.NDArray[np.floating[Any]],
    center: npt.NDArray[np.floating[Any]],
    orientation: AngleInDegrees,
) -> npt.NDArray[np.floating[Any]]:
    """Gets the rotated distance of a point from a center.

    Args:
        point: the initial point.
        center: a center point to use as a reference.
        orientation: the rotation, in degrees.

    Returns: the normalized delta between the point and center, accounting for rotation
    """
    ca = np.cos(orientation * np.pi / 180)
    sa = np.sin(orientation * np.pi / 180)
    rot_mat = np.array([[ca, -sa], [sa, ca]])
    delta = point - center
    return np.array(np.dot(delta, rot_mat))


def _cut_path_with_ray(
    start_point: npt.NDArray[np.floating[Any]],
    start_angle: float | None,
    end_point: npt.NDArray[np.floating[Any]],
    end_angle: float | None,
    path: npt.NDArray[np.floating[Any]],
) -> npt.NDArray[np.float64]:
    """Cuts or extends floating[Any] path given a point and angle to project."""
    import shapely.geometry as sg
    import shapely.ops

    # a distance to approximate infinity to find ray-segment intersections
    far_distance = 10000

    path_cmp = np.copy(path)
    # pad start
    dp = path[0] - path[1]
    d_ext = far_distance / np.sqrt(np.sum(dp**2)) * np.array([dp[0], dp[1]])
    path_cmp[0] += d_ext
    # pad end
    dp = path[-1] - path[-2]
    d_ext = far_distance / np.sqrt(np.sum(dp**2)) * np.array([dp[0], dp[1]])
    path_cmp[-1] += d_ext

    intersections = [sg.Point(path[0]), sg.Point(path[-1])]
    distances: list[float] = []
    ls = sg.LineString(path_cmp)
    for i, angle, point in [(0, start_angle, start_point), (1, end_angle, end_point)]:
        if angle:
            # get intersection
            angle_rad = np.deg2rad(angle)
            dx_far = np.cos(angle_rad) * far_distance
            dy_far = np.sin(angle_rad) * far_distance
            d_far = np.array([dx_far, dy_far])
            ls_ray = sg.LineString([point - d_far, point + d_far])
            intersection = ls.intersection(ls_ray)

            if not isinstance(intersection, sg.Point):
                if not isinstance(intersection, sg.MultiPoint):
                    raise ValueError(
                        f"Expected intersection to be a point, but got {intersection}"
                    )
                _, nearest = shapely.ops.nearest_points(sg.Point(point), intersection)
                intersection = nearest
            intersections[i] = intersection
        else:
            intersection = intersections[i]
        distance = ls.project(intersection)
        distances.append(distance)
    # when trimming the start, start counting at the intersection point, then
    # add all subsequent points
    points = [np.array(intersections[0].coords[0])]
    points.extend(
        [
            np.array(point)
            for point in path[1:-1]
            if distances[0] < ls.project(sg.Point(point)) < distances[1]
        ]
    )
    points.append(np.array(intersections[1].coords[0]))
    return np.array(points)


# Floor on the angular resolution of an auto-computed bend, in degrees per point.
# The arc-length based npoints formula underflows for small radii, so a tight bend
# would otherwise collapse to a 2-point chord (#4557). This floor keeps it curved.
# It is bounded (<= 360 / _MAX_DEG_PER_BEND_POINT points per turn) so it can't blow
# up near angle=0, unlike the inverted 360 / abs(angle) floor removed in #4337.
_MAX_DEG_PER_BEND_POINT = 5.0


def _bend_npoints_floor(angle: float) -> int:
    """Minimum points for an auto-computed bend so it stays a curve, not a chord."""
    return math.ceil(abs(angle) / _MAX_DEG_PER_BEND_POINT) + 1


def arc(
    radius: float | None = 10.0,
    angle: float = 90,
    npoints: int | None = None,
    start_angle: float = -90,
    angular_step: float | None = None,
) -> Path:
    """Returns a radial arc.

    Args:
        radius: minimum radius of curvature.
        angle: total angle of the curve.
        npoints: Number of points used per 360 degrees. Defaults to pdk.bend_points_distance.
        start_angle: initial angle of the curve for drawing, default -90 degrees.
        angular_step: If provided, determines the angular step (in degrees) between points. \
                This overrides npoints calculation.

    Example:
        ```python
        import gdsfactory as gf

        p = gf.path.arc(radius=10, angle=45)
        p.plot()
        ```
    """
    from gdsfactory.pdk import get_active_pdk

    PDK = get_active_pdk()

    if not radius:
        raise ValueError("arc() requires a radius argument")

    if npoints is not None and angular_step is not None:
        raise ValueError(
            "arc() requires either npoints or angular_step, not both. "
            "Use angular_step for angular discretization."
        )

    if angular_step is not None:
        npoints = math.ceil(abs(angle / angular_step)) + 1
    elif not npoints:
        npoints = int(abs(angle) / 360 * radius / PDK.bend_points_distance / 2)
        npoints = max(npoints, _bend_npoints_floor(angle), 2)
    else:
        npoints = max(int(npoints), 2)

    t = np.linspace(
        start_angle * np.pi / 180, (angle + start_angle) * np.pi / 180, npoints
    )
    x = radius * np.cos(t)
    y = radius * (np.sin(t) + 1)
    points = np.array((x, y)).T * np.sign(angle)

    path = Path()
    # Manually add points & adjust start and end angles
    path.points = points
    path.start_angle = start_angle + 90
    path.end_angle = start_angle + angle + 90
    return path


_SQRT_HALF_PI: float = float(np.sqrt(np.pi / 2))
_SQRT_2_OVER_PI: float = float(np.sqrt(2 / np.pi))


def _fresnel_scipy(t: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Evaluate Fresnel integrals via scipy.special.fresnel.

    Args:
        t: 1-D array of normalised clothoid parameter values.

    Returns:
        Array of shape (2, len(t)): [x_coords, y_coords].
    """
    from scipy.special import fresnel

    sin_fresnel, cos_fresnel = fresnel(t * _SQRT_2_OVER_PI)
    return np.array([cos_fresnel * _SQRT_HALF_PI, sin_fresnel * _SQRT_HALF_PI])


def _fresnel(
    R0: float, s: float, num_pts: int, n_iter: int = 8
) -> npt.NDArray[np.floating]:
    """Fresnel integral using scipy.

    The n_iter parameter is accepted for compatibility but ignored.
    """
    t = np.linspace(0, s / float(np.sqrt(2) * R0), num_pts)
    return cast("npt.NDArray[np.floating]", np.sqrt(2) * R0 * _fresnel_scipy(t))


def _fresnel_angular(
    R0: float, s: float, num_pts: int, n_iter: int = 8
) -> npt.NDArray[np.floating]:
    """Fresnel integral with uniform angular sampling via scipy.

    The n_iter parameter is accepted for compatibility but ignored.
    """
    t_max = s / float(np.sqrt(2) * R0)
    theta_max = t_max**2 / 2
    thetas = np.linspace(0, theta_max, num_pts)
    t = np.sqrt(2 * thetas)
    return cast("npt.NDArray[np.floating]", np.sqrt(2) * R0 * _fresnel_scipy(t))


def euler(
    radius: float = 10,
    angle: float = 90,
    p: float = 0.5,
    use_eff: bool = False,
    npoints: int | None = None,
    angular_step: float | None = None,
) -> Path:
    """Returns an euler bend that adiabatically transitions from straight to curved.

    `radius` is the minimum radius of curvature of the bend.
    However, if `use_eff` is set to True, `radius` corresponds to the effective
    radius of curvature (making the curve a drop-in replacement for an arc).
    If p < 1.0, will create a "partial euler" curve as described in Vogelbacher et. al.
    https://dx.doi.org/10.1364/oe.27.031394

    Args:
        radius: minimum radius of curvature.
        angle: total angle of the curve.
        p: Proportion of the curve that is an Euler curve.
        use_eff: If False: `radius` is the minimum radius of curvature of the bend. \
                If True: The curve will be scaled such that the endpoints match an \
                arc with parameters `radius` and `angle`.
        npoints: Number of points used per 360 degrees.
        angular_step: If provided, determines the angular step (in degrees) between points. \
                This overrides npoints calculation.

    Example:
        ```python
        import gdsfactory as gf

        p = gf.path.euler(radius=10, angle=45, p=1, use_eff=True, npoints=720)
        p.plot()
        ```
    """
    from gdsfactory.pdk import get_active_pdk

    if angular_step is not None and npoints is not None:
        raise ValueError(
            "euler() requires either npoints or angular_step, not both. "
            "Use angular_step for angular discretization."
        )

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
    # Rp = inf at alpha=0, but all usages are guarded by is_small_angle
    with np.errstate(divide="ignore"):
        Rp = R0 / np.sqrt(p * alpha)

    pdk = get_active_pdk()
    if angular_step is not None:
        npoints = math.ceil(abs(angle / angular_step)) + 1
        # For angular discretization, distribute points based on angle proportion
        euler_angle = p * angle / 2  # Angle covered by each Euler section
        arc_angle = (
            (1 - p) * angle / 2
        )  # Angle covered by arc section (half, then mirrored)
        num_pts_euler = max(2, math.ceil(euler_angle / angular_step))
        num_pts_arc = max(2, math.ceil(arc_angle / angular_step) + 1)
        npoints = (
            2 * num_pts_euler + num_pts_arc - 2
        )  # Total points (avoiding duplicates)
    else:
        if not npoints:
            npoints = abs(int(angle / 360 * radius / pdk.bend_points_distance / 2))
            npoints = max(npoints, _bend_npoints_floor(angle), 2)
        else:
            npoints = max(int(npoints), 2)
        # Use simplified form: sp/(s0/2) = 2p/(p+1), avoids 0/0 at alpha=0
        num_pts_euler = int(np.round(2 * p / (p + 1) * npoints))
        num_pts_arc = npoints - num_pts_euler

    # Ensure a minimum of 2 points for each euler/arc section
    if npoints <= 2:
        num_pts_euler = 0
        num_pts_arc = 2

    # Small angle threshold in degrees (matches arc() convention)
    is_small_angle = abs(angle) <= 1e-6

    if num_pts_euler > 0:
        if angular_step is not None:
            xbend1, ybend1 = _fresnel_angular(R0, sp, num_pts_euler)
        else:
            xbend1, ybend1 = _fresnel(R0, sp, num_pts_euler)
        xp, yp = xbend1[-1], ybend1[-1]
        # Sinc-based formulas avoid Rp*sin (inf*0 at alpha=0)
        # Rp * sin(p*a/2) = sp/2 * sinc(p*a/(2*pi))
        # Rp * (1-cos(p*a/2)) = (sp^3/8) * sinc^2(p*a/(4*pi))  [using 1-cos=2sin^2]
        # Using sinc(2x) = sinc(x)*cos(pi*x) to compute both from one sinc call
        sinc_quarter = np.sinc(p * alpha / (4 * np.pi))
        dx = xp - sp / 2 * sinc_quarter * np.cos(p * alpha / 4)
        dy = yp - (sp**3 / 8) * sinc_quarter**2
    else:
        xbend1 = ybend1 = np.asarray([], dtype=float)
        dx = 0
        dy = 0

    if not is_small_angle:
        if angular_step is not None:
            # Original angular_step behavior (different from npoints mode)
            arc_angle_section = alpha * (1 - p) / 2
            theta = np.linspace(0, arc_angle_section, num_pts_arc)
            arc_angles = theta + p * alpha / 2
        else:
            # Direct linspace replaces: s = linspace(sp, s0/2), arc_angles = (s-sp)*sqrt(p*a)/R0 + p*a/2
            arc_angles = np.linspace(p * alpha / 2, alpha / 2, num_pts_arc)
        xbend2 = Rp * np.sin(arc_angles) + dx
        ybend2 = Rp * (1 - np.cos(arc_angles)) + dy
    else:
        # Limit is 0 by L'Hopital: Rp*sin(t) ~ sin(a)/sqrt(a) -> 0
        xbend2 = np.zeros(num_pts_arc) + dx
        # Limit is 0: Rp*(1-cos(t)) ~ (1/sqrt(a))*(a^2/2) = a^(3/2)/2 -> 0
        ybend2 = np.zeros(num_pts_arc) + dy

    x = np.concatenate([xbend1, xbend2[1:]])
    y = np.concatenate([ybend1, ybend2[1:]])
    points1 = np.array([x, y]).T
    points2 = np.flipud(np.array([x, -y]).T)

    points2 = rotate_points(points2, angle - 180)
    points2 += -points2[0, :] + points1[-1, :]

    # Use [:-1] to remove duplicate junction point, but [:None] if only 1 point
    points = np.concatenate([points1[: -1 if len(points1) > 1 else None], points2])

    # Find y-axis intersection point to compute Reff
    start_angle = 180 * (angle < 0)
    end_angle = start_angle + angle

    if is_small_angle:
        # Degenerate case: curve collapses to a point, radius is infinite
        Reff = np.inf
        Rmin = np.inf
        scale = 0.0
    else:
        dy = np.tan(np.radians(end_angle - 90)) * points[-1][0]
        Reff = points[-1][1] - dy
        Rmin = Rp
        # Fix degenerate condition at angle == 180
        if np.abs(180 - angle) < 1e-3:
            Reff = points[-1][1] / 2
        scale = radius / Reff if use_eff else radius / Rmin

    points *= scale

    path = Path()

    # Manually add points & adjust start and end angles
    path.points = points
    path.start_angle = start_angle
    path.end_angle = end_angle
    path.info["Reff"] = Reff * scale if not is_small_angle else np.inf
    path.info["Rmin"] = Rmin * scale if not is_small_angle else np.inf
    if mirror:
        path.mirror((1, 0))
    return path


def _find_root_in_range(
    equation: Callable[[float], float],
    variable_range: tuple[float, float],
) -> tuple[float, float]:
    """Find a root of `equation` within the given range using Brent's method.

    Falls back to a coarse scan if the initial bracket has no sign change.

    Args:
        equation: a scalar function f(x) whose zero is sought.
        variable_range: (lower, upper) bounds for the search.

    Returns:
        (root, residual): the found root and the constraint value at it.

    Raises:
        RuntimeError: if no sign change is found within the range.
    """
    var_lo, var_hi = variable_range

    try:
        root = float(optimize.brentq(equation, var_lo, var_hi, xtol=1e-9, maxiter=500))
    except ValueError:
        x_vals = np.linspace(var_lo, var_hi, 1000)
        residuals = [equation(x) for x in x_vals]
        sign_changes = np.where(np.diff(np.sign(residuals)))[0]
        if len(sign_changes) == 0:
            raise RuntimeError(
                f"No root found in [{var_lo}, {var_hi}]. "
                "Verify that the constraint changes sign within the bracket."
            )
        root = float(
            optimize.brentq(
                equation, x_vals[sign_changes[0]], x_vals[sign_changes[0] + 1]
            )
        )

    return root, float(equation(root))


def _topic_theta_of_s(s: float, Rc: float, theta_p: float) -> float:
    """Accumulated angle along the TOP spiral section."""
    return float((4 * Rc * theta_p * s**3 - s**4) / (16 * Rc**4 * theta_p**3))


def _topic_compute_x0_y0(Rc: float, theta_p: float) -> tuple[float, float]:
    """Numerically integrate the Fresnel-like integrals for a given Rc.

    Args:
        Rc: minimum radius of curvature.
        theta_p: transition angle in radians (= p * theta_t).

    Returns:
        (x0, y0): center of the circular arc segment.
    """
    from scipy import integrate

    s_max = 2 * Rc * theta_p

    x0_int, _ = integrate.quad(
        lambda s: np.cos(_topic_theta_of_s(s, Rc, theta_p)), 0, s_max
    )
    y0_int, _ = integrate.quad(
        lambda s: np.sin(_topic_theta_of_s(s, Rc, theta_p)), 0, s_max
    )

    x0 = x0_int - Rc * np.sin(theta_p)
    y0 = y0_int + Rc * np.cos(theta_p)
    return x0, y0


def _topic_compute_top_coordinates(
    Rc: float, theta_p: float, n_points: int = 300
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute (x, y) along the TOP spiral section via Eq. 6 of the paper.

    Integrates:
        x(l) = integral_0^l cos(theta(s)) ds
        y(l) = integral_0^l sin(theta(s)) ds

    where theta(s) = (4*Rc*theta_p*s^3 - s^4) / (16 * Rc^4 * theta_p^3)
    and l ranges from 0 to 2*Rc*theta_p.

    Args:
        Rc: minimum radius of curvature (from solver).
        theta_p: transition angle in radians (= p * theta_t).
        n_points: number of sample points along the curve.

    Returns:
        x_top: x coordinates.
        y_top: y coordinates.
    """
    from scipy import integrate

    l_max = 2 * Rc * theta_p

    l_vals = np.linspace(0, l_max, n_points)
    theta_vals = np.array([_topic_theta_of_s(s, Rc, theta_p) for s in l_vals])

    x_top = integrate.cumulative_trapezoid(np.cos(theta_vals), l_vals, initial=0)
    y_top = integrate.cumulative_trapezoid(np.sin(theta_vals), l_vals, initial=0)

    return x_top, y_top


def topic(
    radius: float = 10.0, angle: float = 90.0, p: float = 0.1, npoints: int = 100
) -> Path:
    """Returns a Third Order Polynomial Interconnected Circular (TOPIC) bend, as described in this publication https://arxiv.org/html/2411.15025v1.

    The bend consists of three parts:
    a. Initial transition from straight to bend, known as TOP segment.
    b. Circular part whose center and radius are calculated analytically.
    c. Mirroring of TOP segment with respect to the bisection of the angle.

    The implementation consists of 5 parts.
    1. Define transition angle as p*angle.
    2. Calculate the center, (x0, y0), radius (Rc) and angle (angle*(1-2*p)) of the circular path.
    3. Generate TOP segment.
    4. Generate circular segment, starting from the end of TOP with center (x0, y0), radius Rc, and angle = angle(1-2*p)
    5. Generate TOP' segment by mirroring TOP with respect to the bisector of the angle.

    Args:
        radius: radius at the start and end of bend.
        angle: total angle of the curve in degrees.
        p: used to calculate the angle of the bend at the end of TOP / start of circular arc, as p*angle. It should be within [0, 0.5).
        npoints: Number of points used per 360 degrees.

    Example:
        ```python
        import gdsfactory as gf

        p = gf.path.topic(radius=10, angle=110, p=0.1, npoints=720)
        p.plot()
        ```
    """
    if p < 0.0 or p >= 0.5:
        raise ValueError(
            "The angle of bend during the transition from the TOP segment to the circular is p*angle . "
            "topic() requires the transition angle to be between 0 (circular bend) and 0.5*angle . "
        )
    if abs(angle) <= 1e-6:
        raise ValueError("The bend's total angle should be larger than 1e-6.")
    if p < 1e-4:
        topic_path = arc(radius=radius, angle=angle, npoints=npoints)
        topic_path.end_angle = angle
        topic_path.info["Rmin"] = radius
        return topic_path

    # 1. Define transition angle as p*angle.
    theta_t = np.radians(angle)
    theta_p = p * theta_t

    def constraint(Rc: float) -> float:
        """Residual of the first equation of the paper: should equal zero."""
        if Rc <= 0:
            return 1e9
        x0, y0 = _topic_compute_x0_y0(Rc, theta_p)
        return float(x0 * np.cos(theta_t / 2) + (y0 - radius) * np.sin(theta_t / 2))

    Rc, _ = _find_root_in_range(constraint, (1e-3 * radius, radius))

    x0, y0 = _topic_compute_x0_y0(Rc, theta_p)

    # Split number of points between TOP, circular and TOP' sections.
    # Circular gets the percentage of total points corresponding to its arc length / the arc length if the whole bend was circular
    n_points_circ = int(npoints * (Rc * (theta_t - 2 * theta_p)) / (radius * theta_t))
    n_points_top = max(2, (npoints - n_points_circ) // 2)

    # Add another point to circular arc if there is one left
    if 2 * n_points_top + n_points_circ == npoints - 1:
        n_points_circ += 1

    # 3. Generate TOP segment.
    x_top, y_top = _topic_compute_top_coordinates(Rc, theta_p, n_points=n_points_top)

    # 4. Generate circular segment, starting from the end of TOP with center (x0, y0), radius Rc, and angle = angle(1-2*p)
    # In order to avoid overlap between TOP's last point and circ first point, ignore the first and last points of the arc.
    theta_list = np.linspace(
        start=theta_p,
        stop=theta_t - theta_p,
        num=n_points_circ + 2,
        endpoint=True,  # n_points_circ+2 to avoid the first and last one
    )

    x_arc = np.array([x0 + Rc * np.sin(theta) for theta in theta_list[1:-1]])
    y_arc = np.array([y0 - Rc * np.cos(theta) for theta in theta_list[1:-1]])

    # 5. Generate TOP' segment by mirroring TOP with respect to the bisector of the angle.
    # The goal is to do a rotation of each point of TOP, centered to (0,radius).
    dist = np.sqrt(x_top**2 + (radius - y_top) ** 2)
    thetas = np.asin(np.clip(x_top / dist, -1, 1))
    # The first point of TOP corresponds to the last point of TOP', this is why we reverse the vectors
    x_top_prime = dist * np.sin(theta_t - thetas)
    x_top_prime = x_top_prime[::-1]
    y_top_prime = radius - dist * np.cos(theta_t - thetas)
    y_top_prime = y_top_prime[::-1]

    x_all = np.concatenate([x_top, x_arc, x_top_prime])
    y_all = np.concatenate([y_top, y_arc, y_top_prime])

    points = np.column_stack((x_all, y_all))

    topic_path = Path()
    topic_path.points = points
    topic_path.end_angle = angle
    topic_path.info["Rmin"] = Rc

    return topic_path


def straight(length: float = 10.0, npoints: int = 2) -> Path:
    """Returns a straight path.

    For transitions you should increase have at least 100 points

    Args:
        length: of straight.
        npoints: number of points.

    """
    if length < 0:
        raise ValueError(f"length = {length} needs to be > 0")
    x = np.linspace(0, length, npoints)
    y = x * 0
    points = np.array((x, y)).T

    p = Path()
    p.append(points)
    return p


def spiral_archimedean(
    min_bend_radius: float, separation: float, number_of_loops: float, npoints: int
) -> Path:
    """Returns an Archimedean spiral.

    Args:
        min_bend_radius: Inner radius of the spiral.
        separation: Half the radial separation between loops in um. The
            current formula is retained for compatibility with existing
            layouts, so adjacent turns are separated by ``2 * separation``.
        number_of_loops: number of loops.
        npoints: number of Points.

    Example:
        ```python
        import gdsfactory as gf

        p = gf.path.spiral_archimedean(min_bend_radius=5, separation=2, number_of_loops=3, npoints=200)
        p.plot()
        ```
    """
    theta = np.linspace(0, number_of_loops * 2 * np.pi, int(npoints))
    points = (separation / np.pi * theta + min_bend_radius)[:, None] * np.column_stack(
        (np.sin(theta), np.cos(theta))
    )
    return Path(points)


def _compute_segments(
    points: npt.NDArray[np.floating[Any]],
) -> tuple[
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.signedinteger[Any]],
]:
    points = np.asarray(points, dtype=float)
    normals = np.diff(points, axis=0)

    tol = 1e-6
    if np.any(np.linalg.norm(normals, axis=1) < tol):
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


def smooth(
    points: npt.NDArray[np.floating[Any]] | Path,
    radius: float = 4.0,
    bend: PathFactory = euler,
    **kwargs: Any,
) -> Path:
    """Returns a smooth Path from a series of waypoints.

    Args:
        points: array-like[N][2] List of waypoints for the path to follow.
        radius: radius of curvature, passed to `bend`.
        bend: bend function that returns a path that round corners.
        kwargs: Extra keyword arguments that will be passed to `bend`.

    Example:
        ```python
        import gdsfactory as gf

        p = gf.path.smooth(([0, 0], [0, 10], [10, 10]))
        p.plot()
        ```
    """
    if isinstance(points, Path):
        points = points.points

    points, normals, ds, theta, dtheta = _compute_segments(points)
    colinear_elements = np.concatenate([[False], np.abs(dtheta) < 1e-6, [False]])
    if np.any(colinear_elements):
        points, normals, ds, theta, dtheta = _compute_segments(
            points[~colinear_elements, :]
        )

    if np.any(np.abs(np.abs(dtheta) - 180) < 1e-6):
        raise ValueError(
            "smooth() received points which double-back on themselves"
            "--turns cannot be computed when going forwards then exactly backwards."
        )

    # FIXME add caching
    # Create arcs
    paths: list[Path] = []
    radii: list[float] = []
    for dt in dtheta:
        P = bend(radius=radius, angle=dt, **kwargs)
        chord = np.linalg.norm(P.points[-1, :] - P.points[0, :])
        r = (chord / 2) / np.sin(np.radians(dt / 2))
        r = np.abs(r)
        radii.append(r)
        paths.append(P)

    d = np.abs(np.array(radii) / np.tan(np.radians(180 - dtheta) / 2))
    encroachment = np.concatenate([[0], d]) + np.concatenate([d, [0]])
    if np.any(encroachment > ds):
        raise ValueError(
            "smooth(): Not enough distance between points to to fit curves."
            "Try reducing the radius or spacing the points out farther"
        )
    p1 = points[1:-1, :] - normals[:-1, :] * d[:, np.newaxis]

    # Move arcs into position
    new_points: list[npt.NDArray[np.floating[Any]]] = []
    new_points.append(np.array([points[0, :]]))
    for n in range(len(dtheta)):
        p = paths[n]
        p.rotate(theta[n] - 0)
        p.move(p1[n])
        new_points.append(p.points)
    new_points.append(np.array([points[-1, :]]))
    new_points_np = np.concatenate(new_points)

    path = Path()
    path.append(new_points_np)
    path.rotate(float(theta[0]))
    path.move(cast("tuple[float, float]", points[0, :]))
    path.start_angle = theta[0]
    path.end_angle = theta[-1]
    return path


__all__ = [
    "Path",
    "along_path",
    "arc",
    "euler",
    "extrude",
    "extrude_transition",
    "smooth",
    "spiral_archimedean",
    "straight",
    "transition",
    "transition_adiabatic",
]
