import gdsfactory as gf
from gdsfactory.component_functions.shapes.rectangle import rectangle
from gdsfactory.component_functions.vias.via import via1
from gdsfactory.component_functions.vias.via_stack import via_stack_m2_m3
import gdsfactory.component_functions as cf


@gf.cell
def via_chain(
    num_vias=100,
    cols=10,
    via="via1",
    contact="via_stack_m2_m3",
    layers_bot=("M1",),
    layers_top=("M2",),
    offsets_top=(0,),
    offsets_bot=(0,),
    via_min_enclosure=1.0,
    min_metal_spacing=1.0,
    contact_offset=0.0,
):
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
    return cf.via_chain(
        num_vias=num_vias,
        cols=cols,
        via=via,
        contact=contact,
        layers_bot=layers_bot,
        layers_top=layers_top,
        offsets_top=offsets_top,
        offsets_bot=offsets_bot,
        via_min_enclosure=via_min_enclosure,
        min_metal_spacing=min_metal_spacing,
        contact_offset=contact_offset,
        rectangle="rectangle",
        rectangles="rectangles",
    )
