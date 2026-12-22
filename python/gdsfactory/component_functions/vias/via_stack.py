"""vias.via_stack: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
import warnings
from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.vias._helpers import _fill
from gdsfactory.snap import snap_to_grid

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


def _offset_xy(offset: float) -> tuple[float, float]:
    """A per-layer offset as an `(x, y)` pair: a scalar applies to both axes."""
    if isinstance(offset, (tuple, list)):
        return offset[0], offset[1]
    return offset, offset


_COMPASS_PORT = {180: "e1", 90: "e2", 0: "e3", 270: "e4"}


def _add_layer_ports(
    c: gf.Component,
    size_x: float,
    size_y: float,
    layers: Sequence[gt.LayerSpec],
    layer_to_port_orientations: dict[str, list[int]] | None = None,
    port_orientations: Sequence[int] | None = None,
    layer_centres: dict[tuple[int, int], float] | None = None,
    layer_sizes: dict[tuple[int, int], tuple[float, float]] | None = None,
    visited_layers: set[tuple[int, int]] | None = None,
    layer_refs: dict[tuple[int, int], gf.Instance] | None = None,
) -> None:
    """Add `e1`..`eN` on each layer named in `layer_to_port_orientations`
    (suffixed with the layer when several layers carry ports), or the top
    layer's `port_orientations`.

    Each port spans the plate perpendicular to its side (`size_y` for an east
    or west port, `size_x` for north/south) and sits at the centre of the
    layer's plate, which `layer_centres` (keyed by resolved layer) shifts for a
    stack whose layers are offset off the origin. `layer_sizes` (also keyed by
    resolved layer) gives a layer a plate larger than `size_x`/`size_y`, as a
    `layer_offsets` entry grows it. `visited_layers`, when given, restricts the
    ports to the layers a caller actually drew: gdsfactory9 adds a layer's ports
    inside its `zip(layers, layer_offsets)` draw loop, so a layer the loop never
    reaches (a short `layer_offsets`) gets none."""
    layer_list = [get_layer(layer) for layer in layers]
    layer_centres = layer_centres or {}
    layer_sizes = layer_sizes or {}
    layer_refs = layer_refs or {}
    config = {}
    if layer_to_port_orientations:
        for key, orientations in layer_to_port_orientations.items():
            layer = get_layer(key)
            if layer not in layer_list:
                raise ValueError("layer_to_port_orientations not in layers")
            config[layer] = list(orientations)
    elif port_orientations:
        config[layer_list[-1]] = list(port_orientations)
    # gdsfactory's `multiple_port_layers` counts the layers the caller named,
    # not the ones the draw loop reached, so the suffix rule uses the full set.
    multi = len(config) > 1
    names = []
    for layer, orientations in config.items():
        if visited_layers is not None and layer not in visited_layers:
            continue
        cy = layer_centres.get(layer, 0.0)
        plate_x, plate_y = layer_sizes.get(layer, (size_x, size_y))
        ref = layer_refs.get(layer)
        for index, orientation in enumerate(orientations):
            angle = orientation % 360
            position = {
                0: (plate_x / 2, cy, plate_y),
                90: (0.0, cy + plate_y / 2, plate_x),
                180: (-plate_x / 2, cy, plate_y),
                270: (0.0, cy - plate_y / 2, plate_x),
            }[angle]
            suffix = f"_{layer[0]}_{layer[1]}" if multi else ""
            port_name = f"e{index + 1}{suffix}"
            compass_port = _COMPASS_PORT[angle]
            link = (
                ref[compass_port]
                if ref is not None and compass_port in ref.ports
                else None
            )
            c.add_port(
                port_name,
                position[0],
                position[1],
                angle,
                gf.rect(layer, position[2]),
                port=link,
            )
            names.append(port_name)
    if names:
        c.add_pin("pad", names)


def _via_geometry(one: gf.Component) -> tuple[float, float, float]:
    """The `(xsize, ysize, enclosure)` a built via records, for a size check."""
    return one.info["xsize"], one.info["ysize"], one.info["enclosure"]


def _fill_stack_via(
    c: gf.Component,
    width: float,
    height: float,
    via_factory: gt.ComponentFactory,
    one: gf.Component,
    slot_horizontal: bool,
    slot_vertical: bool,
) -> None:
    """Fill a `width` x `height` region with `via_name`, as gdsfactory9's
    `via_stack`: a grid of the via, or one slot per row/column when
    `slot_horizontal`/`slot_vertical` replaces each via with a stretched one."""
    w = one.info["xsize"]
    h = one.info["ysize"]
    enclosure = one.info["enclosure"]
    if slot_horizontal:
        slot_width = width - 2 * enclosure
        if slot_width <= 0:
            raise ValueError(
                f"Enclosure cannot be satisfied in slot_horizontal mode: "
                f"width={width}, enclosure={enclosure}"
            )
        one = via_factory(size=(slot_width, h))
    elif slot_vertical:
        slot_height = height - 2 * enclosure
        if slot_height <= 0:
            raise ValueError(
                f"Enclosure cannot be satisfied in slot_vertical mode: "
                f"height={height}, enclosure={enclosure}"
            )
        one = via_factory(size=(w, slot_height))
    _fill(c, width, height, one)


def _check_stack_lengths(layers: int, offsets: int, vias: int) -> None:
    # The via loops zip with the offsets. Omitting the last entry already
    # draws the same stack as an explicit None above the top plate.
    if offsets != layers or vias not in (layers - 1, layers):
        warnings.warn(
            f"Got {layers} layers, {offsets} layer_offsets, {vias} vias",
            stacklevel=4,
        )


def _stack(
    name: str,
    size_x: float,
    size_y: float,
    layers: Sequence[gt.LayerSpec],
    vias: Sequence[gt.ComponentSpecOrComponent | None],
    layer_to_port_orientations: dict[str, list[int]] | None = None,
    port_orientations: Sequence[int] | None = (180, 90, 0, 270),
    layer_offsets: Sequence[float] | None = None,
    correct_size: bool = False,
    slot_horizontal: bool = False,
    slot_vertical: bool = False,
    *,
    compass: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A stack of `layers`, each a `compass` plate grown by its
    `layer_offsets` entry, joined by the `vias` at the same indices (`None`
    skips), with the layer ports of `_add_layer_ports`. `correct_size` grows
    the size to fit a via instead of raising; `slot_horizontal`/`slot_vertical`
    replace each via grid with stretched slots."""
    layers = list(layers)
    vias = list(vias)
    # gdsfactory normalises a falsy `layer_offsets` (None, `[]`, `()`) to one
    # zero per layer, so an empty sequence still draws every layer.
    layer_offsets = list(layer_offsets) if layer_offsets else [0.0] * len(layers)
    _check_stack_lengths(len(layers), len(layer_offsets), len(vias))
    resolved_vias: list[tuple[gt.ComponentFactory, gf.Component] | None] = []
    for via_name, offset in zip(vias, layer_offsets):
        if via_name is None:
            resolved_vias.append(None)
            continue
        offset_x, offset_y = _offset_xy(offset)
        via_factory = gf.get_cell(via_name)
        one = via_factory()
        w, h, enclosure = _via_geometry(one)
        min_width, min_height = w + 2 * enclosure, h + 2 * enclosure
        width, height = size_x + 2 * offset_x, size_y + 2 * offset_y
        if correct_size and (min_width > width or min_height > height):
            warnings.warn(
                f"Changing size from ({width}, {height}) to "
                f"({max(min_width, width)}, {max(min_height, height)}) to fit a via!",
                stacklevel=3,
            )
            size_x = max(size_x, min_width - 2 * offset_x)
            size_y = max(size_y, min_height - 2 * offset_y)
        elif min_width > width or min_height > height:
            raise ValueError(
                f"Enclosure cannot be satisfied: size ({width}, {height}) is too small "
                f"to fit a {(w, h)} um via with enclosure={enclosure}. "
                f"Minimum required size is ({min_width}, {min_height})."
            )
        resolved_vias.append((via_factory, one))
    c = gf.Component(name)
    compass_factory = gf.get_cell(compass)
    layer_sizes = {}
    layer_refs = {}
    for layer, offset in zip(layers, layer_offsets):
        offset_x, offset_y = _offset_xy(offset)
        plate = (size_x + 2 * offset_x, size_y + 2 * offset_y)
        resolved = get_layer(layer)
        layer_sizes[resolved] = plate
        layer_refs[resolved] = c << compass_factory(size=plate, layer=layer)
    for (via_name, offset), resolved in zip(
        zip(vias, layer_offsets), resolved_vias, strict=True
    ):
        if via_name is not None:
            offset_x, offset_y = _offset_xy(offset)
            assert resolved is not None
            via_factory, one = resolved
            _fill_stack_via(
                c,
                size_x + 2 * offset_x,
                size_y + 2 * offset_y,
                via_factory,
                one,
                slot_horizontal,
                slot_vertical,
            )
    _add_layer_ports(
        c,
        size_x,
        size_y,
        layers,
        layer_to_port_orientations,
        port_orientations,
        layer_sizes=layer_sizes,
        visited_layers=set(layer_sizes),
        layer_refs=layer_refs,
    )
    c.info["xsize"], c.info["ysize"] = size_x, size_y
    return c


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
    *,
    compass: gt.ComponentSpecOrComponent,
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
    size_x, size_y = size
    return _stack(
        "via_stack",
        size_x,
        size_y,
        layers,
        vias,
        layer_to_port_orientations=layer_to_port_orientations,
        port_orientations=port_orientations,
        layer_offsets=layer_offsets,
        correct_size=correct_size,
        slot_horizontal=slot_horizontal,
        slot_vertical=slot_vertical,
        compass=compass,
    )


def via_stack_m1_m3(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """`via_stack_m1_mtop` (gdsfactory9's alias).

    Args:
        size: size in x and y.

    Notes:
        gdsfactory9 makes this name the same object as `via_stack_m1_mtop`. Here
        it is its own cell, so the factory scan and the name lookup
        still find it: it draws what `via_stack_m1_mtop` draws, under its own cell
        name.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_m1_m3",
        size_x,
        size_y,
        ("M1", "M2", "MTOP"),
        ("via1", "via2", None),
        compass=compass,
    )


def via_stack_m1_mtop(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """`via_stack` (M1, M2, MTOP).

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_m1_mtop",
        size_x,
        size_y,
        ("M1", "M2", "MTOP"),
        ("via1", "via2", None),
        compass=compass,
    )


def via_stack_m2_m3(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """An M2-MTOP stack.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_m2_m3",
        size_x,
        size_y,
        ("M2", "MTOP"),
        ("via2", None),
        compass=compass,
    )


def via_stack_heater_m2(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """A HEATER-M2 stack, a VIA1 grid between.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_heater_m2",
        size_x,
        size_y,
        ("HEATER", "M2"),
        (None, "via1"),
        compass=compass,
    )


def via_stack_heater_mtop(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """A HEATER-M2-MTOP stack, VIA1 then VIA2 grids between.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_heater_mtop",
        size_x,
        size_y,
        ("HEATER", "M2", "MTOP"),
        (None, "via1", "via2"),
        compass=compass,
    )


def via_stack_heater_m3(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """`via_stack_heater_mtop` (gdsfactory9's alias).

    Args:
        size: size in x and y.

    Notes:
        gdsfactory9 makes this name the same object as `via_stack_heater_mtop`.
        Here it is its own cell, so the factory scan and the name
        lookup still find it: it draws what `via_stack_heater_mtop` draws, under
        its own cell name.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_heater_m3",
        size_x,
        size_y,
        ("HEATER", "M2", "MTOP"),
        (None, "via1", "via2"),
        compass=compass,
    )


def via_stack_heater_mtop_mini(
    size: tuple[float, float] = (4.0, 4.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """A 4x4 `via_stack_heater_mtop`.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_heater_mtop_mini",
        size_x,
        size_y,
        ("HEATER", "M2", "MTOP"),
        (None, "via1", "via2"),
        compass=compass,
    )


def via_stack_slab_m1(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """A SLAB90-M1 stack, a VIAC then a VIA1 grid between.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_slab_m1",
        size_x,
        size_y,
        ("SLAB90", "M1"),
        ("viac", "via1"),
        compass=compass,
    )


def via_stack_slab_m2(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """A SLAB90-M1-M2 stack, VIAC then VIA1 grids between.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_slab_m2",
        size_x,
        size_y,
        ("SLAB90", "M1", "M2"),
        ("viac", "via1", None),
        compass=compass,
    )


def via_stack_slab_m3(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """A SLAB90-M1-M2-MTOP stack, VIAC, VIA1 then VIA2 grids between.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_slab_m3",
        size_x,
        size_y,
        ("SLAB90", "M1", "M2", "MTOP"),
        ("viac", "via1", "via2", None),
        compass=compass,
    )


def via_stack_npp_m1(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """A WG-NPP-M1 stack, a VIAC grid up to M1.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_npp_m1",
        size_x,
        size_y,
        ("WG", "NPP", "M1"),
        (None, None, "viac"),
        compass=compass,
    )


def via_stack_slab_npp_m3(
    size: tuple[float, float] = (11.0, 11.0), *, compass: gt.ComponentSpecOrComponent
) -> gf.Component:
    """A SLAB90-NPP-M1 stack, a VIAC grid up to M1.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    return _stack(
        "via_stack_slab_npp_m3",
        size_x,
        size_y,
        ("SLAB90", "NPP", "M1"),
        (None, None, "viac"),
        compass=compass,
    )


def via_stack_heater_meander_doped(
    size: tuple[float, float] = (1.5, 1.5),
    *,
    compass: gt.ComponentSpecOrComponent,
    via: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A small M1-M2 stack with 0.1 vias for a doped meander heater.
    gdsfactory9's `via_stack` with these layers, vias and size.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    c = gf.Component("via_stack_heater_meander_doped")
    compass_factory = gf.get_cell(compass)
    plates = [
        c << compass_factory(size=(size_x, size_y), layer=layer)
        for layer in ("M1", "M2")
    ]
    via_factory = gf.get_cell(via)
    v = dict(size=(0.1, 0.1), enclosure=0.1, pitch=0.2)
    _fill(c, size_x, size_y, via_factory(**v, layer="VIAC"))
    _fill(c, size_x, size_y, via_factory(**v, layer="VIA1"))
    c.add_ports(plates[-1].ports)
    c.add_pin("pad", ["e1", "e2", "e3", "e4"])
    c.info["xsize"], c.info["ysize"] = size_x, size_y
    return c


def via_stack_heater_ring_pn(
    size: tuple[float, float] = (0.5, 0.5),
    *,
    compass: gt.ComponentSpecOrComponent,
    via: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A small M1-M2-M3 stack with 0.1 vias for a PN ring heater.
    gdsfactory9's `via_stack` with these layers, vias and size.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    c = gf.Component("via_stack_heater_ring_pn")
    compass_factory = gf.get_cell(compass)
    plates = [
        c << compass_factory(size=(size_x, size_y), layer=layer)
        for layer in ("M1", "M2", "M3")
    ]
    via_factory = gf.get_cell(via)
    v = dict(size=(0.1, 0.1), enclosure=0.01, pitch=0.2)
    _fill(c, size_x, size_y, via_factory(**v, layer="VIAC"))
    _fill(c, size_x, size_y, via_factory(**v, layer="VIA1"))
    c.add_ports(plates[-1].ports)
    c.add_pin("pad", ["e1", "e2", "e3", "e4"])
    c.info["xsize"], c.info["ysize"] = size_x, size_y
    return c


def via_stack_slab_m1_horizontal(
    size: tuple[float, float] = (11.0, 11.0),
    *,
    compass: gt.ComponentSpecOrComponent,
    via: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A SLAB90-M1 stack whose vias are horizontal slots. gdsfactory9's
    `via_stack` with these layers, vias and `slot_horizontal`.

    Args:
        size: size in x and y.
    """
    size_x, size_y = size
    c = gf.Component("via_stack_slab_m1_horizontal")
    compass_factory = gf.get_cell(compass)
    plates = [
        c << compass_factory(size=(size_x, size_y), layer=layer)
        for layer in ("SLAB90", "M1")
    ]
    via_factory = gf.get_cell(via)
    enclosure = 1.0
    for layer in ("VIAC", "VIA1"):
        _fill(
            c,
            size_x,
            size_y,
            via_factory(
                size=(size_x - 2 * enclosure, 0.7),
                layer=layer,
                enclosure=enclosure,
                pitch=2.0,
            ),
        )
    c.add_ports(plates[-1].ports)
    c.add_pin("pad", ["e1", "e2", "e3", "e4"])
    c.info["xsize"], c.info["ysize"] = size_x, size_y
    return c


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
    radius = 10.0
    layers = list(layers)
    vias = list(vias)
    layer_offsets = (
        list(layer_offsets) if layer_offsets is not None else [0.0] * len(layers)
    )
    _check_stack_lengths(len(layers), len(layer_offsets), len(vias))
    if layers:
        layer_port = layer_port or layers[-1]
    c = gf.Component("via_stack_corner45")
    if layer_port:
        c.info["layer"] = layer_port
    last_width = width
    for layer, offset in zip(layers, layer_offsets):
        if layer is None:
            continue
        corner_width = width + 2 * offset
        a = corner_width / 2
        points = [
            (0.0, -a),
            (radius + a, radius),
            (radius + a, radius + math.sqrt(2) * corner_width),
            (-math.sqrt(2) * corner_width, -a),
        ]
        c.add_polygon(points, get_layer(layer))
        if layer == layer_port:
            slanted = round(corner_width * math.sqrt(2), 3)
            lay = get_layer(layer)
            c.add_port("e1", -slanted / 2, -a, 270, gf.rect(lay, slanted))
            c.add_port("e2", radius + a, radius + slanted / 2, 0, gf.rect(lay, slanted))
        last_width = corner_width
    a = last_width / 2
    xmin = snap_to_grid(-math.sqrt(2) * last_width)
    ymin = snap_to_grid(-a)
    height = snap_to_grid(radius + math.sqrt(2) * last_width) - ymin
    for via_name, offset in zip(vias, layer_offsets):
        if via_name is None:
            continue
        width45 = 2 * (width + 2 * offset) * math.cos(math.radians(45))
        one = gf.get_cell(via_name)()
        w = one.info["xsize"]
        h = one.info["ysize"]
        enclosure = one.info["enclosure"]
        pitch_x = one.info["column_pitch"]
        pitch_y = one.info["row_pitch"]
        min_width = w + 2 * enclosure
        min_height = h + 2 * enclosure
        if correct_size and (min_width > width45 or min_height > height):
            warnings.warn(
                f"Changing size from ({width}, {height}) to "
                f"({max(min_width, width45)}, {max(min_height, height)}) to fit a via!",
                stacklevel=3,
            )
            width45 = max(min_width, width45)
            height = max(min_height, height)
        elif min_width > width45 or min_height > height:
            raise ValueError(f"{min_width=} > {width45=} or {min_height=} > {height=}")
        xoff_enc = 2 * enclosure * math.cos(math.radians(45))
        y_covered = enclosure
        while y_covered + enclosure < height:
            y = ymin + y_covered + h / 2
            xpos0 = xmin + (y_covered + h) + xoff_enc
            xwidth = (
                width45
                if (y_covered + h) < (height - width45)
                else height - (y_covered + h)
            )
            if min_width <= xwidth:
                vias_per_row = (xwidth - 2 * xoff_enc - 2 * h) / pitch_x + 1
                for i in range(int(vias_per_row)):
                    (c << one).center = (xpos0 + pitch_x * i + w / 2, y)
            y_covered += h + pitch_y
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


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
    c = gf.Component("via_stack_corner45_extended")
    corner = c << gf.get_component(corner, width=width / math.sqrt(2))
    s = gf.get_component(via_stack, size=(length, width))
    (c << s).connect("e1", corner["e1"])
    (c << s).connect("e1", corner["e2"])
    return c
