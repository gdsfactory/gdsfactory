import math
import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.shapes.compass import compass
from gdsfactory.component_functions.vias._helpers import _VIA_CELLS, _fill
from gdsfactory.component_functions.vias.via import via
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.vias.via_stack import _stack


@gf.cell
def via_stack(
    size=(11.0, 11.0),
    layers=("M1", "M2", "MTOP"),
    layer_offsets=None,
    vias=("via1", "via2", None),
    layer_to_port_orientations=None,
    correct_size=False,
    slot_horizontal=False,
    slot_vertical=False,
    port_orientations=(180, 90, 0, 270),
):
    """Rectangular via array stack.

    You can use it to connect different metal layers or metals to silicon.
    You can use the naming convention via_stack_layerSource_layerDestination
    contains 4 ports (e1, e2, e3, e4)

    also know as Via array
    <http://www.vlsi-expert.com/2017/12/vias.html>

    Args:
        size: of the layers.
        layers: layers on which to draw rectangles.
        layer_offsets: Optional offsets for each layer with respect to size. positive grows, negative shrinks the size. If a tuple, it is the offset in x and y.
        vias: vias to use to fill the rectangles.
        layer_to_port_orientations: dictionary of layer to port_orientations.
        correct_size: if True, if the specified dimensions are too small it increases them to the minimum possible to fit a via.
        slot_horizontal: if True, then vias are horizontal.
        slot_vertical: if True, then vias are vertical.
        port_orientations: list of port_orientations to add. None does not add ports.

    Notes:
        A metal stack centred on the origin: the `layers` squares joined by the
        `vias` at the same indices. Ports `e1`..`e4` on the top layer, or the
        `layer_to_port_orientations` given. Each `layer_offsets` entry grows its
        layer (`(x, y)` or a scalar for both); `correct_size` grows the stack to fit
        a via instead of raising; `slot_horizontal`/`slot_vertical` fill with slots.
    """
    return cf.via_stack(
        size=size,
        layers=layers,
        layer_offsets=layer_offsets,
        vias=vias,
        layer_to_port_orientations=layer_to_port_orientations,
        correct_size=correct_size,
        slot_horizontal=slot_horizontal,
        slot_vertical=slot_vertical,
        port_orientations=port_orientations,
        compass="compass",
    )


@gf.cell
def via_stack_m1_m3(size_x=11.0, size_y=11.0):
    """`via_stack` (M1, M2, MTOP).

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_m1_m3(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_m1_mtop(size_x=11.0, size_y=11.0):
    """`via_stack` (M1, M2, MTOP).

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_m1_mtop(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_m2_m3(size_x=11.0, size_y=11.0):
    """An M2-MTOP stack.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_m2_m3(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_heater_m2(size_x=11.0, size_y=11.0):
    """A HEATER-M2 stack, a VIA1 grid between.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_heater_m2(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_heater_mtop(size_x=11.0, size_y=11.0):
    """A HEATER-M2-MTOP stack, VIA1 then VIA2 grids between.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_heater_mtop(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_heater_m3(size_x=11.0, size_y=11.0):
    """`via_stack_heater_mtop`.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_heater_m3(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_heater_mtop_mini(size_x=4.0, size_y=4.0):
    """A 4x4 `via_stack_heater_mtop`.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_heater_mtop_mini(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_slab_m1(size_x=11.0, size_y=11.0):
    """A SLAB90-M1 stack, a VIAC then a VIA1 grid between.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_slab_m1(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_slab_m2(size_x=11.0, size_y=11.0):
    """A SLAB90-M1-M2 stack, VIAC then VIA1 grids between.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_slab_m2(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_slab_m3(size_x=11.0, size_y=11.0):
    """A SLAB90-M1-M2-MTOP stack, VIAC, VIA1 then VIA2 grids between.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_slab_m3(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_npp_m1(size_x=11.0, size_y=11.0):
    """A WG-NPP-M1 stack, a VIAC grid up to M1.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_npp_m1(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_slab_npp_m3(size_x=11.0, size_y=11.0):
    """A SLAB90-NPP-M1 stack, a VIAC grid up to M1.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_slab_npp_m3(size=(size_x, size_y), compass="compass")


@gf.cell
def via_stack_heater_meander_doped(size_x=1.5, size_y=1.5):
    """A small M1-M2 stack with 0.1 vias for a doped meander heater.
    gdsfactory's `via_stack` with these layers, vias and size.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_heater_meander_doped(
        size=(size_x, size_y), compass="compass", via="via"
    )


@gf.cell
def via_stack_heater_ring_pn(size_x=0.5, size_y=0.5):
    """A small M1-M2-M3 stack with 0.1 vias for a PN ring heater.
    gdsfactory's `via_stack` with these layers, vias and size.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_heater_ring_pn(
        size=(size_x, size_y), compass="compass", via="via"
    )


@gf.cell
def via_stack_slab_m1_horizontal(size_x=11.0, size_y=11.0):
    """A SLAB90-M1 stack whose vias are horizontal slots. gdsfactory's
    `via_stack` with these layers, vias and `slot_horizontal`.

    Args:
        size_x: size in x.
        size_y: size in y.
    """
    return cf.via_stack_slab_m1_horizontal(
        size=(size_x, size_y), compass="compass", via="via"
    )


@gf.cell
def via_stack_corner45(
    width=10.0,
    layers=("M1", "M2", "MTOP"),
    layer_offsets=None,
    vias=("via1", "via2", None),
    layer_port=None,
    correct_size=False,
):
    """Rectangular via array stack at a 45 degree angle.

    Args:
        width: of the corner45.
        layers: layers on which to draw rectangles.
        layer_offsets: Optional offsets for each layer with respect to size. positive grows, negative shrinks the size.
        vias: vias to use to fill the rectangles.
        layer_port: if None assumes port is on the last layer.
        correct_size: if True, if the specified dimensions are too small it increases them to the minimum possible to fit a via.

    Notes:
        A 45-degree stack: a chamfered corner on each of `layers`, `e1`/`e2` on
        the slanted `layer_port` edge (its last layer by default), each via grid
        offset by its `layer_offsets` entry. `correct_size` grows the chamfer to fit
        a via instead of raising; gdsfactory's `wire_corner45` keeps its default
        `radius` (10), so the chamfer is 10 regardless of `width`.
    """
    return cf.via_stack_corner45(
        width=width,
        layers=layers,
        layer_offsets=layer_offsets,
        vias=vias,
        layer_port=layer_port,
        correct_size=correct_size,
    )


@gf.cell
def via_stack_corner45_extended(
    corner="via_stack_corner45", via_stack="via_stack", width=3.0, length=10.0
):
    """Rectangular via array stack at a 45 degree angle.

    Args:
        corner: corner component.
        via_stack: for the via stack.
        width: of the corner45.
        length: of the straight.

    Notes:
        A `corner` with a `via_stack` on each of its slanted ports.
    """
    return cf.via_stack_corner45_extended(
        corner=corner, via_stack=via_stack, width=width, length=length
    )
