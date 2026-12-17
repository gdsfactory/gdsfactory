"""pads.pad: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import (
    auto_rename_ports as _auto_rename_ports,
)
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer

__all__ = [
    "pad",
    "pad_array",
    "pad_array0",
    "pad_array180",
    "pad_array270",
    "pad_array90",
    "pad_rectangular",
    "pad_small",
]


def pad(
    size: tuple[float, float] = (100.0, 100.0),
    layer: gt.LayerSpec = "MTOP",
    port_orientation: float = 0,
    port_type: str = "pad",
    port_orientations: Sequence[int] = (180, 90, 0, -90),
    bbox_layers: tuple[gt.LayerSpec, ...] | None = None,
    bbox_offsets: tuple[float, ...] | None = None,
    port_inclusion: float = 0.0,
    *,
    compass: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns rectangular pad with ports.

    Args:
        size: x, y size.
        layer: pad layer.
        port_orientation: in degrees for the center port.
        port_type: port type for pad port.
        port_orientations: list of port_orientations to add. None does not add ports.
        bbox_layers: list of layers.
        bbox_offsets: Optional offsets for each layer with respect to size. positive grows, negative shrinks the size.
        port_inclusion: from edge.

    Notes:
        A pad centred on the origin: the `compass` ports (each `port_inclusion`
        in from its edge) and a `pad` port at the centre facing
        `port_orientation`.
    """
    size_x, size_y = size
    if port_orientation % 90:
        raise ValueError(
            f"port_orientation={port_orientation} must be a multiple of 90"
        )
    c = gf.Component("pad")
    ref = c << gf.get_cell(compass)(
        size=(size_x, size_y),
        layer=layer,
        port_orientations=port_orientations,
        port_inclusion=port_inclusion,
    )
    c.add_ports(ref.ports)
    c.info["size"] = [size_x, size_y]
    c.info["xsize"] = size_x
    c.info["ysize"] = size_y
    width = size_y if port_orientation % 180 == 0 else size_x
    electrical_port(
        c, "pad", 0, 0, port_orientation, width, get_layer(layer), port_type
    )
    for bbox_layer, offset in zip(
        bbox_layers or (), bbox_offsets or (0.0,) * len(bbox_layers or ())
    ):
        c.add_rectangle(
            get_layer(bbox_layer),
            -size_x / 2 - offset,
            -size_y / 2 - offset,
            size_x / 2 + offset,
            size_y / 2 + offset,
        )
    c.add_pin("pad", [*ref.ports.names(), "pad"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def _pad_array(
    name: str,
    columns: int,
    rows: int,
    column_pitch: float,
    row_pitch: float,
    port_orientation: float,
    size: tuple[float, float],
    layer: gt.LayerSpec,
    pad: gt.ComponentSpecOrComponent,
    centered_ports: bool = False,
    auto_rename_ports: bool = False,
) -> gf.Component:
    """The grid `pad_array` and its rotated siblings build, named for the cell.

    **One array reference**, as gdsfactory9 places one: the grid is a property of
    the placement, so the netlist names one `pad` and the store caches one child.
    The ports are computed from the child's edge port and the pitch, exactly as
    gdsfactory9 computes them, rather than read back from the reference.
    `centered_ports` puts each port at its element's centre instead of its
    `port_orientation` edge; `auto_rename_ports` renumbers them `e1`... as
    gdsfactory9's `auto_rename_ports`.
    """
    c = gf.Component(name)
    if pad is not None:
        one = gf.get_component(pad)
    elif size is not None:
        one = gf.get_component(
            gf.c.pad, size=size, layer=layer, port_orientation=port_orientation
        )
    else:
        one = gf.get_component(gf.c.pad, layer=layer, port_orientation=port_orientation)
    reference = c.add_ref(
        one,
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
    )
    # Each promoted port comes from the **reference** — a `PortView` carries the
    # instance it belongs to, which is what the netlist records — moved by the
    # element's offset. The reference lists its child's ports once per element,
    # element-major. Without `centered_ports` the source is the pad's edge port
    # facing `port_orientation`; with it, the pad's centre port, as gdsfactory
    # places its array ports.
    names = list(one.ports.names())
    child_ports = list(reference.ports)[: len(names)]
    if centered_ports:
        base = child_ports[names.index("pad")]
    else:
        edge = {0: "e3", 90: "e2", 180: "e1", 270: "e4"}[port_orientation % 360]
        base = child_ports[names.index(edge)]
    for column in range(columns):
        for row in range(rows):
            port = base.moved(column * column_pitch, row * row_pitch)
            if centered_ports:
                c.add_port(f"e{row + 1}{column + 1}", port=port, port_type="electrical")
            else:
                c.add_port(f"e{row + 1}{column + 1}", port=port)
    if auto_rename_ports:
        _auto_rename_ports(c, [], list(c.ports.names()))
    for port_name in c.ports.names():
        c.add_pin(f"pad_{port_name}", [port_name])
    return c


def pad_array(
    columns: int = 6,
    rows: int = 1,
    column_pitch: float = 150.0,
    row_pitch: float = 150.0,
    port_orientation: float = 0,
    size: tuple[float, float] | None = None,
    layer: gt.LayerSpec = "MTOP",
    pad: gt.ComponentSpecOrComponent | None = None,
    centered_ports: bool = False,
    auto_rename_ports: bool = False,
) -> gf.Component:
    """Returns 2D array of pads.

    Args:
        columns: number of columns.
        rows: number of rows.
        column_pitch: x pitch.
        row_pitch: y pitch.
        port_orientation: port orientation in deg. None for low speed DC ports.
        size: pad size.
        layer: pad layer.
        pad: pad element.
        centered_ports: True add ports to center. False add ports to the edge.
        auto_rename_ports: True to auto rename ports.

    Notes:
        A grid of pads, one port per pad on its `port_orientation` edge, named
        `e<row><column>` from 1. `pad`, when given, is the cell each entry places
        (gdsfactory9's). `centered_ports` puts each port at its element's centre;
        `auto_rename_ports` renumbers them `e1`....
    """
    return _pad_array(
        "pad_array",
        columns,
        rows,
        column_pitch,
        row_pitch,
        port_orientation,
        size,
        layer,
        pad,
        centered_ports,
        auto_rename_ports,
    )


def pad_array90(
    columns: int = 6,
    rows: int = 1,
    column_pitch: float = 150.0,
    row_pitch: float = 150.0,
    size: tuple[float, float] = (100.0, 100.0),
    layer: gt.LayerSpec = "MTOP",
) -> gf.Component:
    """A `pad_array` whose pads face north.

    Args:
        columns: number of columns.
        rows: number of rows.
        column_pitch: x pitch.
        row_pitch: y pitch.
        size: size in x and y.
        layer: pad layer.
    """
    size_x, size_y = size
    return _pad_array(
        "pad_array90",
        columns,
        rows,
        column_pitch,
        row_pitch,
        90,
        (size_x, size_y),
        layer,
        None,
    )


def pad_array180(
    columns: int = 1,
    rows: int = 3,
    column_pitch: float = 150.0,
    row_pitch: float = 150.0,
    size: tuple[float, float] = (100.0, 100.0),
    layer: gt.LayerSpec = "MTOP",
) -> gf.Component:
    """A `pad_array` whose pads face west.

    Args:
        columns: number of columns.
        rows: number of rows.
        column_pitch: x pitch.
        row_pitch: y pitch.
        size: size in x and y.
        layer: pad layer.
    """
    size_x, size_y = size
    return _pad_array(
        "pad_array180",
        columns,
        rows,
        column_pitch,
        row_pitch,
        180,
        (size_x, size_y),
        layer,
        None,
    )


def pad_array270(
    columns: int = 6,
    rows: int = 1,
    column_pitch: float = 150.0,
    row_pitch: float = 150.0,
    size: tuple[float, float] = (100.0, 100.0),
    layer: gt.LayerSpec = "MTOP",
) -> gf.Component:
    """A `pad_array` whose pads face south.

    Args:
        columns: number of columns.
        rows: number of rows.
        column_pitch: x pitch.
        row_pitch: y pitch.
        size: size in x and y.
        layer: pad layer.
    """
    size_x, size_y = size
    return _pad_array(
        "pad_array270",
        columns,
        rows,
        column_pitch,
        row_pitch,
        270,
        (size_x, size_y),
        layer,
        None,
    )


def pad_array0(
    columns: int = 1,
    rows: int = 3,
    column_pitch: float = 150.0,
    row_pitch: float = 150.0,
    size: tuple[float, float] = (100.0, 100.0),
    layer: gt.LayerSpec = "MTOP",
) -> gf.Component:
    """A one-column `pad_array` whose pads face east.

    Args:
        columns: number of columns.
        rows: number of rows.
        column_pitch: x pitch.
        row_pitch: y pitch.
        size: size in x and y.
        layer: pad layer.
    """
    size_x, size_y = size
    return _pad_array(
        "pad_array0",
        columns,
        rows,
        column_pitch,
        row_pitch,
        0,
        (size_x, size_y),
        layer,
        None,
    )


def pad_small(
    size: tuple[float, float] = (80.0, 80.0),
    layer: gt.LayerSpec = "MTOP",
    port_orientation: float = 0,
    *,
    pad: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """An 80 um `pad`.

    Args:
        size: size in x and y.
        layer: pad layer.
        port_orientation: in degrees for the center port.
    """
    size_x, size_y = size
    c = gf.Component("pad_small")
    c.add_ports(
        (
            c
            << gf.get_cell(pad)(
                size=(size_x, size_y), layer=layer, port_orientation=port_orientation
            )
        ).ports
    )
    c.add_pin("pad", ["e1", "e2", "e3", "e4", "pad"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def pad_rectangular(*, pad: gt.ComponentSpecOrComponent) -> gf.Component:
    """An 80x80 `pad`: the generic PDK's `pad_size`, which gdsfactory9's
    `pad_rectangular` reads from the PDK.

    Args:
    """
    c = gf.Component("pad_rectangular")
    c.add_ports((c << gf.get_cell(pad)(size=(80.0, 80.0))).ports)
    c.add_pin("pad", ["e1", "e2", "e3", "e4", "pad"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
