"""vias.via_chain: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["via_chain"]


def via_chain(
    num_vias: int = 100,
    cols: int = 10,
    via: gt.ComponentSpecOrComponent = "via1",
    contact: gt.ComponentSpecOrComponent = "via_stack_m2_m3",
    layers_bot: tuple[str] = ("M1",),
    layers_top: tuple[str] = ("M2",),
    offsets_top: tuple[float, ...] = (0,),
    offsets_bot: tuple[float, ...] = (0,),
    via_min_enclosure: float = 1.0,
    min_metal_spacing: float = 1.0,
    contact_offset: float = 0.0,
    *,
    rectangle: gt.ComponentSpecOrComponent,
    rectangles: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Via chain to extract via resistance.

    Args:
        num_vias: number of vias.
        cols: number of column pairs.
        via: via component.
        contact: contact component.
        layers_bot: list of bottom layers.
        layers_top: list of top layers.
        offsets_top: list of top layer offsets.
        offsets_bot: list of bottom layer offsets.
        via_min_enclosure: via_min_enclosure.
        min_metal_spacing: min_metal_spacing.
        contact_offset: contact offset.

    ```text
        side view:
                                              min_metal_spacing
           ┌────────────────────────────────────┐              ┌────────────────────────────────────┐
           │  layers_top                        │              │                                    │
           │                                    │◄───────────► │                                    │
           └─────────────┬─────┬────────────────┘              └───────────────┬─────┬──────────────┘
                         │     │         via_enclosure                         │     │
                         │     │◄───────────────►                              │     │
                         │     │                                               │     │
                         │     │                                               │     │
                         │width│                                               │     │
                         ◄─────►                                               │     │
                         │     │                                               │     │
           ┌─────────────┴─────┴───────────────────────────────────────────────┴─────┴───────────────┐
           │ layers_bot                                                                              │
           │                                                                                         │
           └─────────────────────────────────────────────────────────────────────────────────────────┘
    ```

    ```text
           ◄─────────────────────────────────────────────────────────────────────────────────────────►
                                         2*e + w + min_metal_spacing + 2*e + w
    ```

    Notes:
        A via chain: a grid of `via` joined by wire arrays. The `layers_bot` /
        `layers_top` wires (up to `len` entries, each grown by its
        `offsets_bot` / `offsets_top` entry) are `rectangles`, the vertical wires
        the top layer's first (`layers_top[0]`), and a `contact` sits at each end.
        The pitches are array references.
    """
    if cols % 2 != 0:
        raise ValueError("cols must be even")
    rows = round(num_vias / cols)
    if rows <= 1:
        raise ValueError("rows must be at least 2")
    if rows % 2 != 0:
        raise ValueError("rows must be even")
    via = gf.get_cell(via)()
    contact = gf.get_cell(contact)()
    via_width = via.xsize
    wire_length = 2 * (2 * via_min_enclosure + via_width) + min_metal_spacing
    wire_width = via_width + 2 * via_min_enclosure
    wire_size = (wire_length, wire_width)
    column_pitch = 2 * via_min_enclosure + min_metal_spacing + via_width
    row_pitch = wire_width + min_metal_spacing
    c = gf.Component("via_chain")
    vias = c.add_ref(
        via,
        0.0,
        0.0,
        columns=cols,
        rows=rows,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
    )
    top_wire = gf.get_cell(rectangles)(
        size=wire_size, layers=layers_top, offsets=offsets_top
    )
    top_wires = c.add_ref(
        top_wire,
        0.0,
        0.0,
        columns=cols // 2,
        rows=rows,
        column_pitch=wire_length + min_metal_spacing,
        row_pitch=wire_width + min_metal_spacing,
    )
    bot_wire = gf.get_cell(rectangles)(
        size=wire_size, layers=layers_bot, offsets=offsets_bot
    )
    bot_wires = c.add_ref(
        bot_wire,
        0.0,
        0.0,
        columns=cols // 2,
        rows=rows,
        column_pitch=wire_length + min_metal_spacing,
        row_pitch=wire_width + min_metal_spacing,
    )
    top_wires.xmin = -via_min_enclosure
    bot_wires.xmin = top_wires.xmin + wire_length / 2 + min_metal_spacing / 2
    bot_wires.ymin = -via_min_enclosure
    top_wires.ymin = -via_min_enclosure
    vias.xmin = top_wires.xmin + via_min_enclosure + column_pitch
    vias.ymin = top_wires.ymin + via_min_enclosure
    vertical = gf.get_cell(rectangle)(
        size=(2 * via_min_enclosure + via_width, 2 * wire_width + min_metal_spacing),
        layer=layers_top[0],
        centered=True,
    )
    right_wires = c.add_ref(
        vertical,
        0.0,
        0.0,
        columns=1,
        rows=rows // 2,
        column_pitch=wire_length + min_metal_spacing,
        row_pitch=2 * (wire_width + min_metal_spacing),
    )
    right_wires.xmax = bot_wires.xmax
    right_wires.ymin = bot_wires.ymin
    left_wires = c.add_ref(
        vertical,
        0.0,
        0.0,
        columns=1,
        rows=rows // 2 - 1,
        column_pitch=wire_length + min_metal_spacing,
        row_pitch=2 * (wire_width + min_metal_spacing),
    )
    left_wires.xmin = top_wires.xmin
    left_wires.ymin = bot_wires.ymin + wire_width + min_metal_spacing
    contact1 = c << contact
    contact2 = c << contact
    contact1.xmax = top_wires.xmin + contact_offset
    contact2.xmax = top_wires.xmin + contact_offset
    contact1.ymax = top_wires.ymin + wire_width + contact_offset
    contact2.ymin = top_wires.ymax - wire_width - contact_offset
    c.add_port("e1", port=contact1["e1"])
    c.add_port("e2", port=contact2["e1"])
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
