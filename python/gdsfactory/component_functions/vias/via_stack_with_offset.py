"""vias.via_stack_with_offset: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import warnings
from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.vias._helpers import _fill
from gdsfactory.component_functions.vias.via_stack import _add_layer_ports

__all__ = [
    "via_stack_with_offset",
    "via_stack_with_offset_m1_m3",
    "via_stack_with_offset_ppp_m1",
]


def _offset_stack(
    name: str,
    size_x: float,
    size_y: float,
    layers: Sequence[gt.LayerSpec],
    vias: Sequence[gt.ComponentSpecOrComponent | None],
    layer_to_port_orientations: dict[str, list[int]] | None = None,
    port_orientations: Sequence[int] = (180, 90, 0, 270),
    sizes: Sequence[tuple[float, float]] | None = None,
    layer_offsets: Sequence[float] | None = None,
    offsets: Sequence[float] | None = None,
    *,
    compass: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`layers` stacked at `y0`, each a `compass` plate grown by its
    `layer_offsets` entry (positive grows, negative shrinks), joined by the
    `vias` at the same indices (`None` skips), with the layer ports of
    `_add_layer_ports` and a bottom enclosure on `layers[-2]`. A per-layer
    `sizes` entry overrides `(size_x, size_y)`; `offsets[i]` moves layer `i`
    and its via up relative to the one below."""
    layers = list(layers)
    vias = list(vias)
    count = len(layers)
    sizes_list = (
        [tuple(entry) for entry in sizes]
        if sizes is not None
        else [(size_x, size_y)] * count
    )
    layer_offsets = list(layer_offsets) if layer_offsets is not None else [0.0] * count
    offsets = list(offsets) if offsets is not None else [0.0] * count
    if len({count, len(layer_offsets), len(vias), len(sizes_list)}) > 1:
        warnings.warn(
            f"Got {count} layers, {len(layer_offsets)} layer_offsets, "
            f"{len(vias)} vias, {len(sizes_list)} sizes",
            stacklevel=3,
        )
    c = gf.Component(name)
    compass_factory = gf.get_cell(compass)
    y0 = 0.0
    layer_ref = None
    centres = {}
    layer_sizes = {}
    layer_refs = {}
    # The layers a port is drawn on. gdsfactory places a plate on the previous
    # layer for a layer without ports (the metal under its via); a port layer
    # gets its ports instead.
    if layer_to_port_orientations:
        port_layers = {get_layer(key) for key in layer_to_port_orientations}
    elif port_orientations:
        port_layers = {get_layer(layers[-1])}
    else:
        port_layers = set()
    last_size = sizes_list[0] if sizes_list else (size_x, size_y)
    for index, (layer, via_name, layer_size, size_offset, offset) in enumerate(
        zip(layers, vias, sizes_list, layer_offsets, offsets)
    ):
        width = layer_size[0] + 2 * size_offset
        height = layer_size[1] + 2 * size_offset
        ref = c << compass_factory(size=(width, height), layer=layer)
        ref.ymin = y0
        layer_ref = ref
        resolved = get_layer(layer)
        centres[resolved] = y0 + height / 2
        layer_sizes[resolved] = (width, height)
        layer_refs[resolved] = ref
        last_size = (width, height)
        if index > 0 and get_layer(layer) not in port_layers:
            previous = c << compass_factory(
                size=(width, height), layer=layers[index - 1]
            )
            previous.ymin = y0
        if via_name is not None:
            _fill(
                c,
                width,
                height,
                gf.get_cell(via_name)(),
                center=(0.0, y0 + height / 2 + offset),
            )
            y0 += height
        y0 += offset
    bottom = c << compass_factory(size=last_size, layer=layers[-2])
    bottom.ymin = layer_ref.ymin
    _add_layer_ports(
        c,
        size_x,
        size_y,
        layers,
        layer_to_port_orientations,
        port_orientations,
        layer_centres=centres,
        layer_sizes=layer_sizes,
        layer_refs=layer_refs,
    )
    if size_x is not None:
        c.info["xsize"], c.info["ysize"] = size_x, size_y
    return c


def via_stack_with_offset(
    layers: Sequence[gt.LayerSpec] = ("PPP", "M1"),
    size: tuple[float, float] = (10.0, 10.0),
    sizes: Sequence[tuple[float, float]] | None = None,
    layer_offsets: Sequence[float] | None = None,
    vias: Sequence[gt.ComponentSpecOrComponent | None] = (None, "viac"),
    offsets: Sequence[float] | None = None,
    layer_to_port_orientations: dict[str, list[int]] | None = None,
    *,
    compass: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Rectangular layer transition with offset between layers.

    Args:
        layers: layer specs between vias.
        size: for all vias array.
        sizes: Optional size for each via array. Overrides size.
        layer_offsets: Optional offsets for each layer with respect to size. positive grows, negative shrinks the size.
        vias: via spec for previous layer. None for no via.
        offsets: optional offset for each layer relatively to the previous one. By default it only offsets by size[1] if there is a via.
        layer_to_port_orientations: Optional dictionary with layer to port orientations.

        side view

    ```text
         __________________________
        |                          |
        |                          | layers[2]
        |__________________________|           vias[2] = None
        |                          |
        | layer_offsets[1]+size    | layers[1]
        |__________________________|
            |     |
            vias[1]
         ___|_____|__
        |            |
        |  sizes[0]  |  layers[0]
        |____________|
    ```

            vias[0] = None

    Notes:
        A PPP-to-M1 transition: `layers` stacked, each a `compass` plate grown
        by its `layer_offsets` entry, joined by the `vias` (None skips). `sizes`
        overrides `size` per layer; `offsets[i]` moves layer `i` relative to the
        previous one.
    """
    if sizes and layer_offsets:
        raise ValueError("You need to set either sizes or layer_offsets")
    if size and sizes:
        raise ValueError("You need to set either size or sizes")
    size_x, size_y = size if size is not None else (None, None)
    return _offset_stack(
        "via_stack_with_offset",
        size_x,
        size_y,
        layers,
        vias,
        layer_to_port_orientations=layer_to_port_orientations,
        sizes=sizes,
        layer_offsets=layer_offsets,
        offsets=offsets,
        compass=compass,
    )


def via_stack_with_offset_ppp_m1(
    size: tuple[float, float] = (10.0, 10.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """`via_stack_with_offset` (PPP to M1).

    Args:
        size: size in x and y.

        side view

    ```text
         __________________________
        |                          |
        |                          | layers[2]
        |__________________________|           vias[2] = None
        |                          |
        | layer_offsets[1]+size    | layers[1]
        |__________________________|
            |     |
            vias[1]
         ___|_____|__
        |            |
        |  sizes[0]  |  layers[0]
        |____________|
    ```

            vias[0] = None
    """
    size_x, size_y = size
    return _offset_stack(
        "via_stack_with_offset_ppp_m1",
        size_x,
        size_y,
        ("PPP", "M1"),
        (None, "viac"),
        compass=compass,
    )


def via_stack_with_offset_m1_m3(
    size: tuple[float, float] = (10.0, 10.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """`via_stack_with_offset` from M1 through M2 to MTOP.

    Args:
        size: size in x and y.

        side view

    ```text
         __________________________
        |                          |
        |                          | layers[2]
        |__________________________|           vias[2] = None
        |                          |
        | layer_offsets[1]+size    | layers[1]
        |__________________________|
            |     |
            vias[1]
         ___|_____|__
        |            |
        |  sizes[0]  |  layers[0]
        |____________|
    ```

            vias[0] = None
    """
    size_x, size_y = size
    return _offset_stack(
        "via_stack_with_offset_m1_m3",
        size_x,
        size_y,
        ("M1", "M2", "MTOP"),
        (None, "via1", "via2"),
        compass=compass,
    )
