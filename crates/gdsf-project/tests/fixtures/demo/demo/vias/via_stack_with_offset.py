import gdsfactory as gf
from gdsfactory.component_functions.shapes.compass import compass
from gdsfactory.component_functions.vias._helpers import _VIA_CELLS, _fill
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.vias.via_stack_with_offset import _offset_stack
@gf.cell
def via_stack_with_offset(layers=("PPP", "M1"), size=(10.0, 10.0), sizes=None,
                          layer_offsets=None, vias=(None, "viac"), offsets=None,
                          layer_to_port_orientations=None):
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
    return cf.via_stack_with_offset(layers=layers, size=size, sizes=sizes,
                                       layer_offsets=layer_offsets, vias=vias,
                                       offsets=offsets,
                                       layer_to_port_orientations=layer_to_port_orientations, compass="compass")

@gf.cell
def via_stack_with_offset_ppp_m1(size_x=10.0, size_y=10.0):
    """`via_stack_with_offset` (PPP to M1).

    Args:
        size_x: size in x.
        size_y: size in y.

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
    return cf.via_stack_with_offset_ppp_m1(size_x=size_x, size_y=size_y, compass="compass")

@gf.cell
def via_stack_with_offset_m1_m3(size_x=10.0, size_y=10.0):
    """`via_stack_with_offset` from M1 through M2 to MTOP.

    Args:
        size_x: size in x.
        size_y: size in y.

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
    return cf.via_stack_with_offset_m1_m3(size_x=size_x, size_y=size_y, compass="compass")
