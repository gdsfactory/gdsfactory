import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["bump_pad", "bump_pad_grid"]


@gf.cell
def bump_pad(
    size: float = 36.244,
    layer: gt.LayerSpec = "MTOP",
    port_width: float = 10.0,
    port_layer: gt.LayerSpec = "M2",
    add_via: bool = True,
    port_type: str = "pad",
) -> gf.Component:
    """Returns rectangular pad with ports.

    Args:
        size: octagon edge of octagon.
        layer: bump pad layer.
        port_width: width of the port for electrical routing.
        port_layer: layer of the port for electrical routing.
        add_via: whether to add a via stack.
        port_type: port type for pad port without a via stack, whose own type is kept.

    Notes:
        A bump pad: an `octagon` with four `via_stack`s on its edges, their
        `e1`..`e4` ports re-exported on `port_layer` (gdsfactory9's `bump_pad`).
        Without `add_via`, the octagon's own `o1`/`o3`/`o5`/`o7` ports become
        `e1`..`e4`.
    """
    return cf.bump_pad(
        size=size,
        layer=layer,
        port_width=port_width,
        port_layer=port_layer,
        add_via=add_via,
        port_type=port_type,
        octagon="octagon",
        via_stack="via_stack",
    )


@gf.cell
def bump_pad_grid(
    columns: int = 6,
    rows: int = 6,
    column_pitch: float = 121.89,
    row_pitch: float = 132.66,
    offset: float = 66.33,
    port_width: float = 10.0,
    port_layer: gt.LayerSpec = "M2",
    size: float = 36.244,
    layer: gt.LayerSpec = "MTOP",
    add_via: bool = True,
    auto_rename_ports: bool = False,
    skip_pads: list[tuple[int, int]] | None = None,
) -> gf.Component:
    """Returns 2D array of bump pads.

    Args:
        columns: number of columns.
        rows: number of rows.
        column_pitch: x pitch.
        row_pitch: y pitch.
        offset: offset for alternating columns.
        port_width: width of the port for electrical routing.
        port_layer: layer of the port for electrical routing.
        size: pad size.
        layer: bump pad layer.
        add_via: whether to add a via stack.
        auto_rename_ports: True to auto rename ports.
        skip_pads: list of (col, row) tuples to skip.

    Notes:
        A `columns` x `rows` grid of `bump_pad`s, odd columns raised by
        `offset`; each pad's ports are prefixed `e{row}_{col}_` (gdsfactory9's
        `bump_pad_grid`). With `auto_rename_ports`, they are renumbered
        clockwise as `e1`... as gdsfactory9's `Component.auto_rename_ports` does.
    """
    return cf.bump_pad_grid(
        columns=columns,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        offset=offset,
        port_width=port_width,
        port_layer=port_layer,
        size=size,
        layer=layer,
        add_via=add_via,
        auto_rename_ports=auto_rename_ports,
        skip_pads=skip_pads,
        bump_pad="bump_pad",
    )
