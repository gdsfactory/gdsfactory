from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "via_stack",
    "via_stack_corner45",
    "via_stack_corner45_extended",
    "via_stack_heater_m2",
    "via_stack_heater_m3",
    "via_stack_heater_meander_doped",
    "via_stack_heater_mtop",
    "via_stack_heater_mtop_mini",
    "via_stack_heater_ring_pn",
    "via_stack_m1_m3",
    "via_stack_m1_mtop",
    "via_stack_m2_m3",
    "via_stack_npp_m1",
    "via_stack_slab_m1",
    "via_stack_slab_m1_horizontal",
    "via_stack_slab_m2",
    "via_stack_slab_m3",
    "via_stack_slab_npp_m3",
]


@gf.cell
def via_stack(
    size: tuple[float, float] = (11.0, 11.0),
    layers: Sequence[gt.LayerSpec] = ("M1", "M2", "MTOP"),
    layer_offsets: Sequence[float] | None = None,
    vias: Sequence[gt.ComponentSpecOrComponent | None] = ("via1", "via2", None),
    layer_to_port_orientations: dict[str, list[int]] | None = None,
    correct_size: bool = False,
    slot_horizontal: bool = False,
    slot_vertical: bool = False,
    port_orientations: Sequence[int] | None = (180, 90, 0, 270),
) -> gf.Component:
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
        vias: vias to use to fill the rectangles: each a via cell spec (a
            name or the cell itself, resolved with `gf.get_cell`) or None.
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
        compass=gf.c.compass,
    )


@gf.cell
def via_stack_m1_m3(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """`via_stack_m1_mtop` (gdsfactory9's alias).

    Args:
        size: size in x and y.

    Notes:
        gdsfactory9 makes this name the same object as `via_stack_m1_mtop`. Here
        it is its own cell, so the factory scan and the name lookup
        still find it: it draws what `via_stack_m1_mtop` draws, under its own cell
        name.
    """
    return cf.via_stack_m1_m3(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_m1_mtop(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """`via_stack` (M1, M2, MTOP).

    Args:
        size: size in x and y.
    """
    return cf.via_stack_m1_mtop(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_m2_m3(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """An M2-MTOP stack.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_m2_m3(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_heater_m2(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """A HEATER-M2 stack, a VIA1 grid between.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_heater_m2(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_heater_mtop(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """A HEATER-M2-MTOP stack, VIA1 then VIA2 grids between.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_heater_mtop(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_heater_m3(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """`via_stack_heater_mtop` (gdsfactory9's alias).

    Args:
        size: size in x and y.

    Notes:
        gdsfactory9 makes this name the same object as `via_stack_heater_mtop`.
        Here it is its own cell, so the factory scan and the name
        lookup still find it: it draws what `via_stack_heater_mtop` draws, under
        its own cell name.
    """
    return cf.via_stack_heater_m3(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_heater_mtop_mini(
    size: tuple[float, float] = (4.0, 4.0),
) -> gf.Component:
    """A 4x4 `via_stack_heater_mtop`.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_heater_mtop_mini(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_slab_m1(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """A SLAB90-M1 stack, a VIAC then a VIA1 grid between.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_slab_m1(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_slab_m2(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """A SLAB90-M1-M2 stack, VIAC then VIA1 grids between.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_slab_m2(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_slab_m3(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """A SLAB90-M1-M2-MTOP stack, VIAC, VIA1 then VIA2 grids between.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_slab_m3(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_npp_m1(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """A WG-NPP-M1 stack, a VIAC grid up to M1.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_npp_m1(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_slab_npp_m3(size: tuple[float, float] = (11.0, 11.0)) -> gf.Component:
    """A SLAB90-NPP-M1 stack, a VIAC grid up to M1.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_slab_npp_m3(size=size, compass=gf.c.compass)


@gf.cell
def via_stack_heater_meander_doped(
    size: tuple[float, float] = (1.5, 1.5),
) -> gf.Component:
    """A small M1-M2 stack with 0.1 vias for a doped meander heater.
    gdsfactory9's `via_stack` with these layers, vias and size.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_heater_meander_doped(size=size, compass=gf.c.compass, via="via")


@gf.cell
def via_stack_heater_ring_pn(size: tuple[float, float] = (0.5, 0.5)) -> gf.Component:
    """A small M1-M2-M3 stack with 0.1 vias for a PN ring heater.
    gdsfactory9's `via_stack` with these layers, vias and size.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_heater_ring_pn(size=size, compass=gf.c.compass, via="via")


@gf.cell
def via_stack_slab_m1_horizontal(
    size: tuple[float, float] = (11.0, 11.0),
) -> gf.Component:
    """A SLAB90-M1 stack whose vias are horizontal slots. gdsfactory9's
    `via_stack` with these layers, vias and `slot_horizontal`.

    Args:
        size: size in x and y.
    """
    return cf.via_stack_slab_m1_horizontal(size=size, compass=gf.c.compass, via="via")


@gf.cell
def via_stack_corner45(
    width: float = 10.0,
    layers: Sequence[gt.LayerSpec | None] = ("M1", "M2", "MTOP"),
    layer_offsets: Sequence[float] | None = None,
    vias: Sequence[gt.ComponentSpecOrComponent | None] = ("via1", "via2", None),
    layer_port: gt.LayerSpec | None = None,
    correct_size: bool = False,
) -> gf.Component:
    """Rectangular via array stack at a 45 degree angle.

    Args:
        width: of the corner45.
        layers: layers on which to draw rectangles.
        layer_offsets: Optional offsets for each layer with respect to size. positive grows, negative shrinks the size.
        vias: vias to use to fill the rectangles: each a via cell spec (a
            name or the cell itself, resolved with `gf.get_cell`) or None.
        layer_port: if None assumes port is on the last layer.
        correct_size: if True, if the specified dimensions are too small it increases them to the minimum possible to fit a via.

    Notes:
        A 45-degree stack: a chamfered corner on each of `layers`, `e1`/`e2` on
        the slanted `layer_port` edge (its last layer by default), each via grid
        offset by its `layer_offsets` entry. `correct_size` grows the chamfer to fit
        a via instead of raising; gdsfactory9's `wire_corner45` keeps its default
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
    corner: gt.ComponentSpecOrComponent = "via_stack_corner45",
    via_stack: gt.ComponentSpecOrComponent = "via_stack",
    width: float = 3.0,
    length: float = 10.0,
) -> gf.Component:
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
