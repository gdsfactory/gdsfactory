"""shapes.compass: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.snap import snap_to_grid2x

__all__ = ["compass"]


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
    size_x, size_y = snap_to_grid2x(size)
    if size_x <= 0 or size_y <= 0:
        raise ValueError(f"size ({size_x}, {size_y}) must be positive")
    c = gf.Component("compass")
    lay = get_layer(layer)
    c.add_rectangle(lay, -size_x / 2, -size_y / 2, size_x / 2, size_y / 2)
    orientations = [] if port_orientations is None else list(port_orientations)
    if port_type:
        # gdsfactory's fixed names and sides: e1 is west (180), e2 north (90),
        # e3 east (0) and e4 south (270 or -90). Each is added only when its
        # orientation is among `port_orientations`.
        sides = {
            180: (-size_x / 2 + port_inclusion, 0.0, size_y),
            90: (0.0, size_y / 2 - port_inclusion, size_x),
            0: (size_x / 2 - port_inclusion, 0.0, size_y),
            270: (0.0, -size_y / 2 + port_inclusion, size_x),
        }
        names = []
        for name, angle in (("e1", 180), ("e2", 90), ("e3", 0), ("e4", 270)):
            if angle not in orientations and not (angle == 270 and -90 in orientations):
                continue
            x, y, width = sides[angle]
            electrical_port(c, name, x, y, angle, width, lay, port_type)
            names.append(name)
        if auto_rename_ports:
            from gdsfactory.component_functions._geometry import auto_rename_ports

            auto_rename_ports(
                c,
                names if port_type == "optical" else [],
                names if port_type != "optical" else [],
            )
        electrical = [port.name for port in c.ports if port.port_type == "electrical"]
        if port_type == "electrical" and electrical:
            c.add_pin("pad", electrical)
    return c
