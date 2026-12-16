from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "via_stack_with_offset",
    "via_stack_with_offset_m1_m3",
    "via_stack_with_offset_ppp_m1",
]


@gf.cell
def via_stack_with_offset(
    layers: Sequence[gt.LayerSpec] = ("PPP", "M1"),
    size: tuple[float, float] = (10.0, 10.0),
    sizes: Sequence[tuple[float, float]] | None = None,
    layer_offsets: Sequence[float] | None = None,
    vias: Sequence[gt.ComponentSpecOrComponent | None] = (None, "viac"),
    offsets: Sequence[float] | None = None,
    layer_to_port_orientations: dict[str, list[int]] | None = None,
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
    return cf.via_stack_with_offset(
        layers=layers,
        size=size,
        sizes=sizes,
        layer_offsets=layer_offsets,
        vias=vias,
        offsets=offsets,
        layer_to_port_orientations=layer_to_port_orientations,
        compass=gf.c.compass,
    )


@gf.cell
def via_stack_with_offset_ppp_m1(
    size: tuple[float, float] = (10.0, 10.0),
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
    return cf.via_stack_with_offset_ppp_m1(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_with_offset_m1_m3(
    size: tuple[float, float] = (10.0, 10.0),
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
    return cf.via_stack_with_offset_m1_m3(size=size, compass=gf.c.compass)
