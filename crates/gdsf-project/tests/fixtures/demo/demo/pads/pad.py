import gdsfactory as gf
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.shapes.compass import compass
import gdsfactory.component_functions as cf


@gf.cell(symbol="pad")
def pad(
    size=(100.0, 100.0),
    layer="MTOP",
    port_orientation=0,
    port_type="pad",
    port_orientations=(180, 90, 0, -90),
    bbox_layers=None,
    bbox_offsets=None,
    port_inclusion=0.0,
):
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
        compass="compass",
    )


@gf.cell
def pad_array(
    columns=6,
    rows=1,
    column_pitch=150.0,
    row_pitch=150.0,
    port_orientation=0,
    size=None,
    layer="MTOP",
    pad=None,
    centered_ports=False,
    auto_rename_ports=False,
):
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
        (gdsfactory's). `centered_ports` puts each port at its element's centre;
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
    columns=6,
    rows=1,
    column_pitch=150.0,
    row_pitch=150.0,
    size_x=100.0,
    size_y=100.0,
    layer="MTOP",
):
    """A `pad_array` whose pads face north.

    Args:
        columns: number of columns.
        rows: number of rows.
        column_pitch: x pitch.
        row_pitch: y pitch.
        size_x: size in x.
        size_y: size in y.
        layer: pad layer.
    """
    return cf.pad_array90(
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        size=(size_x, size_y),
        layer=layer,
    )


@gf.cell
def pad_array180(
    columns=1,
    rows=3,
    column_pitch=150.0,
    row_pitch=150.0,
    size_x=100.0,
    size_y=100.0,
    layer="MTOP",
):
    """A `pad_array` whose pads face west.

    Args:
        columns: number of columns.
        rows: number of rows.
        column_pitch: x pitch.
        row_pitch: y pitch.
        size_x: size in x.
        size_y: size in y.
        layer: pad layer.
    """
    return cf.pad_array180(
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        size=(size_x, size_y),
        layer=layer,
    )


@gf.cell
def pad_array270(
    columns=6,
    rows=1,
    column_pitch=150.0,
    row_pitch=150.0,
    size_x=100.0,
    size_y=100.0,
    layer="MTOP",
):
    """A `pad_array` whose pads face south.

    Args:
        columns: number of columns.
        rows: number of rows.
        column_pitch: x pitch.
        row_pitch: y pitch.
        size_x: size in x.
        size_y: size in y.
        layer: pad layer.
    """
    return cf.pad_array270(
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        size=(size_x, size_y),
        layer=layer,
    )


@gf.cell
def pad_array0(
    columns=1,
    rows=3,
    column_pitch=150.0,
    row_pitch=150.0,
    size_x=100.0,
    size_y=100.0,
    layer="MTOP",
):
    """A one-column `pad_array` whose pads face east.

    Args:
        columns: number of columns.
        rows: number of rows.
        column_pitch: x pitch.
        row_pitch: y pitch.
        size_x: size in x.
        size_y: size in y.
        layer: pad layer.
    """
    return cf.pad_array0(
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        size=(size_x, size_y),
        layer=layer,
    )


@gf.cell
def pad_small(size_x=80.0, size_y=80.0, layer="MTOP", port_orientation=0):
    """An 80 um `pad`.

    Args:
        size_x: size in x.
        size_y: size in y.
        layer: pad layer.
        port_orientation: in degrees for the center port.
    """
    return cf.pad_small(
        size=(size_x, size_y), layer=layer, port_orientation=port_orientation, pad="pad"
    )


@gf.cell
def pad_rectangular():
    """An 80x80 `pad`: the generic PDK's `pad_size`, which gdsfactory's
    `pad_rectangular` reads from the PDK.

    Args:
    """
    return cf.pad_rectangular(pad="pad")
