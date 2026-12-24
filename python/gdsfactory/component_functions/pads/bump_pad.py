"""pads.bump_pad: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer

__all__ = ["bump_pad", "bump_pad_grid"]


def bump_pad(
    size: float = 36.244,
    layer: gt.LayerSpec = "MTOP",
    port_width: float = 10.0,
    port_layer: gt.LayerSpec = "M2",
    add_via: bool = True,
    port_type: str = "pad",
    *,
    octagon: gt.ComponentSpecOrComponent,
    via_stack: gt.ComponentSpecOrComponent,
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
    c = gf.Component("bump_pad")
    rect = c << gf.get_cell(octagon)(
        side_length=size, port_width=port_width, layer=layer
    )
    if add_via:
        via_n = c << gf.get_cell(via_stack)()
        via_n.y = rect["o5"].y - via_n["e1"].width / 2
        electrical_port(
            c,
            "e2",
            *via_n["e2"].center,
            via_n["e2"].angle,
            via_n["e2"].width,
            get_layer(port_layer),
            via_n["e2"].port_type,
            link=via_n["e2"],
        )
        via_e = c << gf.get_cell(via_stack)()
        via_e.x = rect["o3"].x - via_e["e1"].width / 2
        electrical_port(
            c,
            "e3",
            *via_e["e3"].center,
            via_e["e3"].angle,
            via_e["e3"].width,
            get_layer(port_layer),
            via_e["e3"].port_type,
            link=via_e["e3"],
        )
        via_s = c << gf.get_cell(via_stack)()
        via_s.y = rect["o1"].y + via_s["e1"].width / 2
        electrical_port(
            c,
            "e4",
            *via_s["e4"].center,
            via_s["e4"].angle,
            via_s["e4"].width,
            get_layer(port_layer),
            via_s["e4"].port_type,
            link=via_s["e4"],
        )
        via_w = c << gf.get_cell(via_stack)()
        via_w.x = rect["o7"].x + via_w["e1"].width / 2
        electrical_port(
            c,
            "e1",
            *via_w["e1"].center,
            via_w["e1"].angle,
            via_w["e1"].width,
            get_layer(port_layer),
            via_w["e1"].port_type,
            link=via_w["e1"],
        )
    else:
        for index, corner in enumerate((1, 3, 5, 7)):
            port = rect[f"o{corner}"]
            electrical_port(
                c,
                f"e{index + 1}",
                *port.center,
                port.angle,
                port_width,
                get_layer(layer),
                port_type,
                link=port,
            )
    c.info["size"] = size
    c.add_pin("pad", list(c.ports.names()))
    return c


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
    *,
    bump_pad: gt.ComponentSpecOrComponent,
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
    c = gf.Component("bump_pad_grid")
    one = gf.get_cell(bump_pad)(
        size=size,
        layer=layer,
        port_width=port_width,
        port_layer=port_layer,
        add_via=add_via,
    )
    for col in range(columns):
        for row in range(rows):
            if skip_pads is not None and (col, row) in skip_pads:
                continue
            pad = c << one
            pad.center = (col * column_pitch, row * row_pitch + (col % 2) * offset)
            c.add_ports(pad.ports, prefix=f"e{row + 1}_{col + 1}_")
    for name in c.ports.names():
        c.add_pin(name, [name])
    if auto_rename_ports:
        from gdsfactory.component_functions._geometry import auto_rename_ports

        auto_rename_ports(c, [], [p.name for p in c.ports])
    return c
