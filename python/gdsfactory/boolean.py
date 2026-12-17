"""gdsfactory10's mirror of gdsfactory9's ``boolean.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from gdsfactory._migration import MirrorTypeDivergence

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from gdsfactory._gdsf import Component

from gdsfactory._gdsf import Instance, boolean
from gdsfactory._migration import mirrors

__all__ = ["boolean", "get_ref_shapes"]


@mirrors(
    "gdsfactory.boolean.get_ref_shapes",
    type_divergence={
        "ref": "gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference",
        "return": "gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kf.kdb.Region",
    },
)
def get_ref_shapes(
    ref: Annotated[
        Component | Instance,
        MirrorTypeDivergence(
            "gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference"
        ),
    ],
    layer_index: int,
) -> Annotated[
    list[NDArray[np.float64]],
    MirrorTypeDivergence(
        "gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kf.kdb.Region"
    ),
]:
    """A component's shapes on a layer as a list of polygons, as gdsfactory9's.

    Re-modeled: gdsfactory10 has no klayout `Region` (so the result is the boundary
    point arrays directly) and no separate reference type, so `ref` is a
    `Component` and `layer_index` a `(layer, datatype)` pair.

    Args:
        ref: [type_divergence: gdsfactory10 takes Component | Instance instead of gdsfactory9's Component | ComponentReference] Component or placed instance reference.
        layer_index: Layer index.

    Returns:
        [type_divergence: gdsfactory10 returns list[NDArray[np.float64]] instead of gdsfactory9's kf.kdb.Region] Result of type `list[NDArray[np.float64]]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.boolean import get_ref_shapes

        c = gf.components.straight(length=10)
        len(get_ref_shapes(c, (1, 0)))
        ```
    """
    import numpy as np

    from gdsfactory.pdk import get_layer_tuple

    layer = get_layer_tuple(layer_index)
    source = ref.to_component() if isinstance(ref, Instance) else ref
    return [
        np.asarray(polygon, dtype=np.float64)
        for polygon in source.get_polygons_points(layer=layer)
    ]
