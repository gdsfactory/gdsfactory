from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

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


@gf.cell(symbol="pad")
def pad(
    size: tuple[float, float] = (100.0, 100.0),
    layer: gt.LayerSpec = "MTOP",
    port_orientation: float = 0,
    port_type: str = "pad",
    port_orientations: Sequence[int] = (180, 90, 0, -90),
    bbox_layers: tuple[gt.LayerSpec, ...] | None = None,
    bbox_offsets: tuple[float, ...] | None = None,
    port_inclusion: float = 0.0,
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
    return cf.pad(
        size=size,
        layer=layer,
        port_orientation=port_orientation,
        port_type=port_type,
        port_orientations=port_orientations,
        bbox_layers=bbox_layers,
        bbox_offsets=bbox_offsets,
        port_inclusion=port_inclusion,
        compass=gf.c.compass,
    )


@gf.cell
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
    return cf.pad_array(
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        port_orientation=port_orientation,
        size=size,
        layer=layer,
        pad=pad,
        centered_ports=centered_ports,
        auto_rename_ports=auto_rename_ports,
    )


@gf.cell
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
    return cf.pad_array90(
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        size=size,
        layer=layer,
    )


@gf.cell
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
    return cf.pad_array180(
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        size=size,
        layer=layer,
    )


@gf.cell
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
    return cf.pad_array270(
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        size=size,
        layer=layer,
    )


@gf.cell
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
    return cf.pad_array0(
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        size=size,
        layer=layer,
    )


@gf.cell
def pad_small(
    size: tuple[float, float] = (80.0, 80.0),
    layer: gt.LayerSpec = "MTOP",
    port_orientation: float = 0,
) -> gf.Component:
    """An 80 um `pad`.

    Args:
        size: size in x and y.
        layer: pad layer.
        port_orientation: in degrees for the center port.
    """
    return cf.pad_small(
        size=size, layer=layer, port_orientation=port_orientation, pad=gf.c.pad
    )


@gf.cell
def pad_rectangular() -> gf.Component:
    """An 80x80 `pad`: the generic PDK's `pad_size`, which gdsfactory9's
    `pad_rectangular` reads from the PDK.

    Args:
    """
    return cf.pad_rectangular(pad=gf.c.pad)
