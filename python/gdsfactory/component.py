"""gdsfactory10's mirror of gdsfactory9's ``component.py``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Annotated, Unpack, overload

import numpy as np

from gdsfactory import _gdsf
from gdsfactory._gdsf import Component, Instance
from gdsfactory._migration import MirrorTypeDivergence, mirrors
from gdsfactory._removed import module_getattr, removed

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from gdsfactory._cell import _Cell, _CellOptions, _Factory
    from gdsfactory.routing.route_bundle import Route as Route
    from gdsfactory.typings import Coordinates


__all__ = [
    "AddPortError",
    "Component",
    "ComponentAllAngle",
    "ComponentBase",
    "Instance",
    "Route",
    "boolean_and",
    "boolean_not",
    "boolean_operations",
    "boolean_or",
    "boolean_xor",
    "cell_without_validator",
    "container",
    "copy",
    "ensure_tuple_of_tuples",
    "nets_to_connections",
    "points_to_polygon",
    "size",
]


class AddPortError(ValueError):
    """Raised when adding a port fails (gdsfactory9's ``AddPortError``)."""


ComponentAllAngle = Component
"""gdsfactory9's all-angle component; gdsfactory10 has one component type."""

ComponentBase = Component
"""gdsfactory9's component base; gdsfactory10 has one component type."""


@mirrors(
    "gdsfactory.component.boolean_and",
    alternative={
        "region1": "component1",
        "region2": "component2",
    },
    type_divergence={
        "component1": "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region",
        "component2": "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region",
        "return": "gdsfactory10 returns Component instead of gdsfactory9's kdb.Region",
    },
)
def boolean_and(
    component1: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region"
        ),
    ],
    component2: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region"
        ),
    ],
) -> Annotated[
    Component,
    MirrorTypeDivergence(
        "gdsfactory10 returns Component instead of gdsfactory9's kdb.Region"
    ),
]:
    """The intersection of two components, as gdsfactory9's.

    Re-modeled over the Rust boolean (`a` not (`a` not `b`)).

    Args:
        component1: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] First component operand.
        component2: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] Second component operand.

    gdsfactory9 Args:
        region1: [alternative -> component1] Use `component1` instead.
        region2: [alternative -> component2] Use `component2` instead.

    Returns:
        [type_divergence: gdsfactory10 returns Component instead of gdsfactory9's kdb.Region] Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.component import boolean_and

        a = gf.components.rectangle(size=(6, 4))
        b = gf.components.rectangle(size=(4, 6))
        boolean_and(a, b).plot()
        ```
    """
    from gdsfactory._gdsf import boolean

    return boolean(component1, boolean(component1, component2, "not"), "not")


@mirrors(
    "gdsfactory.component.boolean_not",
    alternative={
        "region1": "component1",
        "region2": "component2",
    },
    type_divergence={
        "component1": "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region",
        "component2": "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region",
        "return": "gdsfactory10 returns Component instead of gdsfactory9's kdb.Region",
    },
)
def boolean_not(
    component1: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region"
        ),
    ],
    component2: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region"
        ),
    ],
) -> Annotated[
    Component,
    MirrorTypeDivergence(
        "gdsfactory10 returns Component instead of gdsfactory9's kdb.Region"
    ),
]:
    """`component1` minus `component2`, as gdsfactory9's.

    Args:
        component1: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] First component operand.
        component2: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] Second component operand.

    gdsfactory9 Args:
        region1: [alternative -> component1] Use `component1` instead.
        region2: [alternative -> component2] Use `component2` instead.

    Returns:
        [type_divergence: gdsfactory10 returns Component instead of gdsfactory9's kdb.Region] Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.component import boolean_not

        a = gf.components.rectangle(size=(6, 4))
        b = gf.components.rectangle(size=(3, 2))
        boolean_not(a, b).plot()
        ```
    """
    from gdsfactory._gdsf import boolean

    return boolean(component1, component2, "not")


boolean_operations = {
    "or": lambda a, b: boolean_or(a, b),
    "and": lambda a, b: boolean_and(a, b),
    "xor": lambda a, b: boolean_xor(a, b),
    "not": lambda a, b: boolean_not(a, b),
}
"""The boolean operations by name, as gdsfactory's `boolean_operations`."""


@mirrors(
    "gdsfactory.component.boolean_or",
    alternative={
        "region1": "component1",
        "region2": "component2",
    },
    type_divergence={
        "component1": "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region",
        "component2": "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region",
        "return": "gdsfactory10 returns Component instead of gdsfactory9's kdb.Region",
    },
)
def boolean_or(
    component1: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region"
        ),
    ],
    component2: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region"
        ),
    ],
) -> Annotated[
    Component,
    MirrorTypeDivergence(
        "gdsfactory10 returns Component instead of gdsfactory9's kdb.Region"
    ),
]:
    """The union of two components, as gdsfactory9's.

    Re-modeled: the components are placed by reference in a new component.

    Args:
        component1: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] First component operand.
        component2: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] Second component operand.

    gdsfactory9 Args:
        region1: [alternative -> component1] Use `component1` instead.
        region2: [alternative -> component2] Use `component2` instead.

    Returns:
        [type_divergence: gdsfactory10 returns Component instead of gdsfactory9's kdb.Region] Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.component import boolean_or

        a = gf.components.rectangle(size=(6, 2))
        b = gf.components.rectangle(size=(2, 6))
        boolean_or(a, b).plot()
        ```
    """
    from gdsfactory._gdsf import Component

    c = Component()
    c << component1
    c << component2
    return c


@mirrors(
    "gdsfactory.component.boolean_xor",
    alternative={
        "region1": "component1",
        "region2": "component2",
    },
    type_divergence={
        "component1": "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region",
        "component2": "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region",
        "return": "gdsfactory10 returns Component instead of gdsfactory9's kdb.Region",
    },
)
def boolean_xor(
    component1: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region"
        ),
    ],
    component2: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 takes Component instead of gdsfactory9's kdb.Region"
        ),
    ],
) -> Annotated[
    Component,
    MirrorTypeDivergence(
        "gdsfactory10 returns Component instead of gdsfactory9's kdb.Region"
    ),
]:
    """The symmetric difference of two components, as gdsfactory9's.

    Args:
        component1: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] First component operand.
        component2: [type_divergence: gdsfactory10 takes Component instead of gdsfactory9's kdb.Region] Second component operand.

    gdsfactory9 Args:
        region1: [alternative -> component1] Use `component1` instead.
        region2: [alternative -> component2] Use `component2` instead.

    Returns:
        [type_divergence: gdsfactory10 returns Component instead of gdsfactory9's kdb.Region] Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.component import boolean_xor

        a = gf.components.rectangle(size=(6, 4))
        b = gf.components.rectangle(size=(4, 6))
        len(boolean_xor(a, b).get_polygons()[(1, 0)])
        ```
    """
    c = boolean_or(
        boolean_not(component1, component2), boolean_not(component2, component1)
    )
    return c


class _LazyCellWithoutValidator:
    """gdsfactory9's `cell_without_validator`; forwards to `gdsfactory.cell`."""

    @overload
    def __call__(self, func: _Factory, /) -> _Cell: ...
    @overload
    def __call__(
        self, **kwargs: Unpack[_CellOptions]
    ) -> Callable[[_Factory], _Cell]: ...
    def __call__(
        self, *args: _Factory, **kwargs: Unpack[_CellOptions]
    ) -> _Cell | Callable[[_Factory], _Cell]:
        from gdsfactory._cell import cell

        if not args:
            return cell(**kwargs)
        return cell(*args, **kwargs)


cell_without_validator = _LazyCellWithoutValidator()
"""`gdsfactory.cell`, as gdsfactory's `cell_without_validator`."""


def container(
    component: _gdsf.Component,
    function: Callable[..., object] | None = None,
    copy_ports: bool = True,
    **kwargs: object,
) -> _gdsf.Component:
    """A new component holding a reference to `component`, as gdsfactory9's.

    `function(component=c, **kwargs)` runs after the reference is placed, so
    `**kwargs` forwards to it (gdsfactory9's API).
    """
    from gdsfactory._resolve import get_component

    if not isinstance(component, Component):
        component = get_component(component)
    c = Component()
    reference = c << component
    if copy_ports:
        c.add_ports(reference.ports)
    if function:
        function(component=c, **kwargs)
    c.copy_child_info(component)
    return c


def _offset_polygon(
    points: Sequence[tuple[float, float]] | NDArray[np.float64], offset: float
) -> NDArray[np.float64]:
    """A polygon offset outward by `offset` (vertex bisectors, exact for a box)."""

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) >= 2 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    n = len(pts)
    signed = float(
        np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    )
    if signed < 0:
        pts = pts[::-1]
    out = []
    for i in range(n):
        p0, p1, p2 = pts[i - 1], pts[i], pts[(i + 1) % n]
        e1, e2 = p1 - p0, p2 - p1

        def outward(edge: NDArray[np.float64]) -> NDArray[np.float64]:
            v = np.array([edge[1], -edge[0]])
            length = np.linalg.norm(v)
            return v / length if length else v

        n1, n2 = outward(e1), outward(e2)
        bisector = n1 + n2
        length = np.linalg.norm(bisector)
        bisector = bisector / length if length else n1
        denom = float(bisector @ n1)
        out.append(p1 + bisector * (offset / denom if abs(denom) > 1e-12 else offset))
    return np.array(out)


@mirrors(
    "gdsfactory.component.copy",
    type_divergence={
        "region": "gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region",
        "return": "gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region",
    },
)
def copy(
    region: Annotated[
        Sequence[NDArray[np.float64]],
        MirrorTypeDivergence(
            "gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region"
        ),
    ],
) -> Annotated[
    list[NDArray[np.float64]],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region"
    ),
]:
    """A copy of a region (a sequence of polygons), as gdsfactory9's `copy`.

    Re-modeled: gdsfactory10 has no klayout `Region`, so `region` is an iterable of
    `(n, 2)` point arrays and the copy is a list of those arrays.

    Args:
        region: [type_divergence: gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region] Region.

    Returns:
        [type_divergence: gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region] Result of type `list[NDArray[np.float64]]`.

    Example:
        ```gdsf
        from gdsfactory.component import copy

        region = [[(0, 0), (4, 0), (4, 2), (0, 2)]]
        len(copy(region))
        ```
    """
    return [np.asarray(polygon, dtype=np.float64).copy() for polygon in region]


@mirrors("gdsfactory.component.ensure_tuple_of_tuples")
def ensure_tuple_of_tuples(
    points: np.ndarray | Sequence[Sequence[float]],
) -> Sequence[Sequence[float]]:
    """Points as a tuple of `(x, y)` tuples, as gdsfactory9's.

    Args:
        points: Sequence of (x, y) coordinates in um.

    Returns:
        Result of type `tuple[tuple[float, float], ...]`.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.component import ensure_tuple_of_tuples

        ensure_tuple_of_tuples(np.array([[0, 0], [10, 5]]))
        ```
    """
    if isinstance(points, np.ndarray):
        points = tuple(map(tuple, points.tolist()))
    elif isinstance(points, list):
        if len(points) > 0 and isinstance(points[0], (np.ndarray, list)):
            points = tuple(tuple(point) for point in points)
    return points


@mirrors("gdsfactory.component.nets_to_connections")
def nets_to_connections(
    nets: list[dict[str, str]],
    connections: dict[str, str],
) -> dict[str, str]:
    """Merge a netlist's nets into a connections dict, as gdsfactory9's.

    Raises on a port used twice (the SAX multiply-connected limitation).

    Args:
        nets: Nets.
        connections: Connections.

    Returns:
        Result of type `dict[str, str]`.

    Example:
        ```gdsf
        from gdsfactory.component import nets_to_connections

        nets_to_connections([{"p1": "a,o2", "p2": "b,o1"}], {})
        ```
    """
    connections = dict(connections)
    used = set(connections.keys())
    used.update(connections.values())
    for net in nets:
        p = net["p1"]
        q = net["p2"]
        if p in used:
            _q = (
                connections[p]
                if p in connections
                else next(k for k, v in connections.items() if v == p)
            )
            raise ValueError(
                "SAX currently does not support multiply connected ports. "
                f"Got {p}<->{q} and {p}<->{_q}"
            )
        if q in used:
            _p = (
                connections[q]
                if q in connections
                else next(k for k, v in connections.items() if v == q)
            )
            raise ValueError(
                "SAX currently does not support multiply connected ports. "
                f"Got {p}<->{q} and {_p}<->{q}"
            )
        connections[p] = q
        used.add(p)
        used.add(q)
    return connections


@mirrors(
    "gdsfactory.component.points_to_polygon",
    type_divergence={
        "return": "gdsfactory10 returns NDArray[np.float64] instead of gdsfactory9's kdb.Polygon | kdb.DPolygon | kdb.Region",
    },
)
def points_to_polygon(
    points: Coordinates,
) -> Annotated[
    NDArray[np.float64],
    MirrorTypeDivergence(
        "gdsfactory10 returns NDArray[np.float64] instead of gdsfactory9's kdb.Polygon | kdb.DPolygon | kdb.Region"
    ),
]:
    """A polygon from points, as gdsfactory9's.

    Re-modeled: gdsfactory10 has no klayout `Polygon`, so the points come back as a
    NumPy array.

    Args:
        points: Sequence of (x, y) coordinates in um.

    Returns:
        [type_divergence: gdsfactory10 returns NDArray[np.float64] instead of gdsfactory9's kdb.Polygon | kdb.DPolygon | kdb.Region] Result of type `NDArray[np.float64]`.

    Example:
        ```gdsf
        from gdsfactory.component import points_to_polygon

        points_to_polygon([(0, 0), (5, 0), (5, 2), (0, 2)]).shape
        ```
    """
    return np.asarray(points, dtype=np.float64)


@mirrors(
    "gdsfactory.component.size",
    type_divergence={
        "region": "gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region",
        "return": "gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region",
    },
)
def size(
    region: Annotated[
        Sequence[NDArray[np.float64]],
        MirrorTypeDivergence(
            "gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region"
        ),
    ],
    offset: float,
    dbu: float = 1000.0,
) -> Annotated[
    list[NDArray[np.float64]],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region"
    ),
]:
    """Grow a region by `offset`, as gdsfactory9's `size`.

    Re-modeled: `region` is an iterable of `(n, 2)` point arrays; `dbu` is
    accepted for compatibility and the offset is in microns.

    Args:
        region: [type_divergence: gdsfactory10 takes Sequence[NDArray[np.float64]] instead of gdsfactory9's kdb.Region] Region.
        offset: Transverse offset in um.
        dbu: Dbu.

    Returns:
        [type_divergence: gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kdb.Region] Result of type `list[NDArray[np.float64]]`.

    Example:
        ```gdsf
        from gdsfactory.component import size

        sized = size([[(0, 0), (4, 0), (4, 2), (0, 2)]], offset=0.5)
        sized[0].round(3).tolist()
        ```
    """
    return [_offset_polygon(polygon, offset) for polygon in region]


removed(
    "gdsfactory.component",
    "ComponentReference",
    "gdsfactory10's placed reference is `Instance`; the old ComponentReference name is "
    "not carried",
)


def __getattr__(name: str) -> type[Route]:
    if name == "Route":
        from gdsfactory.routing.route_bundle import Route

        return Route
    return module_getattr(__name__, name)
