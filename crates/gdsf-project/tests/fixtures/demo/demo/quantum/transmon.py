import gdsfactory as gf
from gdsfactory.component_functions._geometry import electrical_port
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.quantum._helpers import _place
from gdsfactory.component_functions.shapes.circle import circle
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.quantum.transmon import _junction_and_links


@gf.cell
def transmon(
    pad_width=200.0,
    pad_height=100.0,
    pad_gap=6.0,
    junction_width=0.15,
    junction_height=0.3,
    island_width=10.0,
    island_height=4.0,
    layer_metal="WG",
    layer_junction="SLAB150",
    layer_island="WG",
    port_type="electrical",
):
    """Creates a transmon qubit with Josephson junction.

    A transmon qubit consists of two capacitor pads connected by a Josephson junction.
    The junction creates an anharmonic oscillator that can be used as a qubit.

    Args:
        pad_width: Width of each capacitor pad in μm.
        pad_height: Height of each capacitor pad in μm.
        pad_gap: Gap between the two pads in μm.
        junction_width: Width of the Josephson junction in μm.
        junction_height: Height of the Josephson junction in μm.
        island_width: Width of the central island in μm.
        island_height: Height of the central island in μm.
        layer_metal: Layer for the metal pads.
        layer_junction: Layer for the Josephson junction.
        layer_island: Layer for the central island.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the transmon geometry.

    Notes:
        A transmon: two pads `pad_gap` apart about an island and a Josephson
        junction; ports `left_pad` and `right_pad` at the pads' outer edges.
    """
    return cf.transmon(
        pad_width=pad_width,
        pad_height=pad_height,
        pad_gap=pad_gap,
        junction_width=junction_width,
        junction_height=junction_height,
        island_width=island_width,
        island_height=island_height,
        layer_metal=layer_metal,
        layer_junction=layer_junction,
        layer_island=layer_island,
        port_type=port_type,
        rectangle="rectangle",
    )


@gf.cell
def transmon_circular(
    pad_radius=100.0,
    pad_gap=6.0,
    junction_width=0.15,
    junction_height=0.3,
    island_radius=5.0,
    layer_metal="WG",
    layer_junction="SLAB150",
    layer_island="WG",
    port_type="electrical",
):
    """Creates a circular transmon qubit with Josephson junction.

    A circular variant of the transmon qubit with circular capacitor pads.

    Args:
        pad_radius: Radius of each circular capacitor pad in μm.
        pad_gap: Gap between the two pads in μm.
        junction_width: Width of the Josephson junction in μm.
        junction_height: Height of the Josephson junction in μm.
        island_radius: Radius of the central circular island in μm.
        layer_metal: Layer for the metal pads.
        layer_junction: Layer for the Josephson junction.
        layer_island: Layer for the central island.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the circular transmon geometry.

    Notes:
        A `transmon` with round pads and island.
    """
    return cf.transmon_circular(
        pad_radius=pad_radius,
        pad_gap=pad_gap,
        junction_width=junction_width,
        junction_height=junction_height,
        island_radius=island_radius,
        layer_metal=layer_metal,
        layer_junction=layer_junction,
        layer_island=layer_island,
        port_type=port_type,
        circle="circle",
        rectangle="rectangle",
    )
