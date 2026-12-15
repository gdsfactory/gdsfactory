"""gdsfactory10's mirror of gdsfactory9's ``utils.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from gdsfactory._migration import MirrorTypeDivergence

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from gdsfactory.typings import ComponentSpec, Coordinates


from typing import Any, TypeGuard

from gdsfactory._gdsf import Component
from gdsfactory._migration import mirrors

__all__ = ["is_component_spec", "to_kdb_dpoints"]


@mirrors("gdsfactory.utils.is_component_spec")
def is_component_spec(obj: Any) -> TypeGuard[ComponentSpec]:
    """Whether `obj` names, builds or is a component, as gdsfactory9's.

    Re-modeled: a gdsfactory10 `Component` is a spec; klayout's cell is not a concern.

    Args:
        obj: Obj.

    Returns:
        Result of type `TypeGuard[ComponentSpec]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.utils import is_component_spec

        (is_component_spec("straight"), is_component_spec(gf.components.straight()), is_component_spec(123))
        ```
    """
    return isinstance(obj, (str, dict, Component)) or callable(obj)


@mirrors(
    "gdsfactory.utils.to_kdb_dpoints",
    type_divergence={
        "return": "gdsfactory10 returns list[tuple[float, float]] instead of gdsfactory9's list[kdb.DPoint]",
    },
)
def to_kdb_dpoints(
    points: Coordinates | NDArray[np.floating[Any]],
) -> Annotated[
    list[tuple[float, float]],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[tuple[float, float]] instead of gdsfactory9's list[kdb.DPoint]"
    ),
]:
    """Points as `(x, y)` pairs, as gdsfactory9's `to_kdb_dpoints`.

    Re-modeled: gdsfactory10 has no klayout `DPoint`, so each point is a plain
    `(x, y)` tuple.

    Args:
        points: Sequence of (x, y) coordinates in um.

    Returns:
        [type_divergence: gdsfactory10 returns list[tuple[float, float]] instead of gdsfactory9's list[kdb.DPoint]] Result of type `list[tuple[float, float]]`.

    Example:
        ```gdsf
        from gdsfactory.utils import to_kdb_dpoints

        to_kdb_dpoints([(0, 0), (10, 5)])
        ```
    """
    return [(float(point[0]), float(point[1])) for point in points]
