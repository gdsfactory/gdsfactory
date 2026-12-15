from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["compass"]


@gf.cell
def compass(
    size: tuple[float, float] = (4.0, 2.0),
    layer: gt.LayerSpec = "WG",
    port_type: str | None = "electrical",
    port_inclusion: float = 0.0,
    port_orientations: Sequence[int] = (180, 90, 0, -90),
    auto_rename_ports: bool = True,
) -> gf.Component:
    """Rectangle with ports on each edge (north, south, east, and west).

    Args:
        size: rectangle size.
        layer: tuple (int, int).
        port_type: optical, electrical.
        port_inclusion: from edge.
        port_orientations: list of port_orientations to add. None does not add ports.
        auto_rename_ports: auto rename ports.

    Notes:
        A rectangle centred on the origin with a port on each side, one per
        `port_orientations` entry (west, north, east, south by default), each set
        `port_inclusion` in from its edge. As gdsfactory9's, the size is snapped to
        the 2x grid (`snap_to_grid2x`), so a half-dbu size lands on an even edge
        and its corners fall on the grid, and `auto_rename_ports` renumbers the
        electrical ports clockwise (west, north, east, south) as gdsfactory9's
        `auto_rename_ports` does.
    """
    return cf.compass(
        size=size,
        layer=layer,
        port_type=port_type,
        port_inclusion=port_inclusion,
        port_orientations=port_orientations,
        auto_rename_ports=auto_rename_ports,
    )
