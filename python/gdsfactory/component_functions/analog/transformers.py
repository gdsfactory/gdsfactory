"""analog.transformers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from collections.abc import Callable, Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory._stub import stub
from gdsfactory.component_functions._geometry import electrical_port, sweep
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.vias._helpers import _fit_count
from gdsfactory.component_functions.xsections import metal_routing

__all__ = [
    "get_extended_layer_stack",
    "stacked_transformer",
    "symmetric_transformer",
    "transformer_concentric_secondary",
    "via3",
]


def _zip(xs: list[float], ys: list[float]) -> list[tuple[float, float]]:
    """`xs` and `ys` zipped into points."""
    return list(zip(xs, ys))


def _mirror_x(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """`points` mirrored about the y axis."""
    return [(-x, y) for x, y in points]


def _map_y(
    points: Sequence[tuple[float, float]], f: Callable[..., float]
) -> list[tuple[float, float]]:
    """`points` with `f` applied to each y, as gdsfactory9's `_map_y`."""
    return [(x, f(y)) for x, y in points]


def _via_component_info(
    via_component: gf.Component,
) -> tuple[float, float, float, float, float]:
    """`(xsize, ysize, enclosure, column_pitch, row_pitch)` from a via's `info`."""
    for key in ("xsize", "ysize", "enclosure", "column_pitch", "row_pitch"):
        if key not in via_component.info:
            raise ValueError(f"via {via_component.name!r} is missing {key!r} info")
    return (
        via_component.info["xsize"],
        via_component.info["ysize"],
        via_component.info["enclosure"],
        via_component.info["column_pitch"],
        via_component.info["row_pitch"],
    )


def _routing_geometric_45(
    w: float, s: float, x0: float, y0: float, extend: float = 0.0
) -> list[tuple[float, float]]:
    """A 45-degree crossing-routing polygon, centred `(x0, y0)` (gdsfactory9's)."""
    root2 = math.sqrt(2)
    g = (root2 - 1) * s
    d = (root2 - 1) * w
    h = w + s + (root2 - 1) * (2 * s + w)
    x_upper = [-h / 2, -h / 2 + g, h / 2 - g - d, h / 2]
    y_upper = [-s / 2, -s / 2, s / 2 + w, s / 2 + w]
    x_lower = [-h / 2, -h / 2 + g + d, h / 2 - g, h / 2]
    y_lower = [-s / 2 - w, -s / 2 - w, s / 2, s / 2]
    if extend > 0:
        x_upper = [-h / 2 - extend, *x_upper, h / 2 + extend]
        y_upper = [-s / 2, *y_upper, s / 2 + w]
        x_lower = [-h / 2 - extend, *x_lower, h / 2 + extend]
        y_lower = [-s / 2 - w, *y_lower, s / 2]
    xs = [v + x0 for v in x_upper] + [v + x0 for v in reversed(x_lower)]
    ys = [v + y0 for v in y_upper] + [v + y0 for v in reversed(y_lower)]
    return list(zip(xs, ys))


def _pgs(d: float, w: float, s: float) -> list[list[tuple[float, float]]]:
    """A Manhattan fishbone patterned ground shield filling a `d` x `d`
    square centred on the origin (gdsfactory9's)."""
    big_r = d / 2
    pitch = w + s
    strips = [[(-w / 2, -big_r), (-w / 2, big_r), (w / 2, big_r), (w / 2, -big_r)]]
    k_max = math.floor((big_r - w / 2) / pitch)
    for k in range(-k_max, k_max + 1):
        yc = k * pitch
        yb, yt = yc - w / 2, yc + w / 2
        strips.append([(-big_r, yb), (-big_r, yt), (big_r, yt), (big_r, yb)])
    return strips


def _add_via_array(
    c: gf.Component,
    via_component: gf.Component,
    cx: float,
    cy: float,
    avail_x: float,
    avail_y: float,
) -> gf.Instance:
    """A grid of `via_component` filling an `avail_x` x `avail_y` box centred
    on `(cx, cy)`, as many as fit at the via's pitch (gdsfactory9's fill)."""
    w, h, _enclosure, pitch_x, pitch_y = _via_component_info(via_component)
    columns = _fit_count(avail_x - w, pitch_x)
    rows = _fit_count(avail_y - h, pitch_y)
    ref = c.add_ref(
        via_component,
        columns=columns,
        rows=rows,
        column_pitch=pitch_x,
        row_pitch=pitch_y,
    )
    ref.move((cx - ref.xsize / 2 + w / 2, cy - ref.ysize / 2 + h / 2))
    return ref


def _via_array_at(
    c: gf.Component,
    via_component: gf.Component,
    cx: float,
    cy: float,
    extend: float,
    width: float,
    enclosure: float,
) -> None:
    """A via array near `(cx, cy)` with its long axis along whichever of x/y is
    farther from the origin (gdsfactory9's crossing-via placement)."""
    dx = (1 if cx > 0 else -1 if cx < 0 else 0) * (extend - width) / 2
    dy = (1 if cy > 0 else -1 if cy < 0 else 0) * (extend - width) / 2
    avail_extend = extend - 2 * enclosure
    avail_width = width - 2 * enclosure
    if abs(cy) > abs(cx):
        _add_via_array(c, via_component, cx + dx, cy, avail_extend, avail_width)
    else:
        _add_via_array(c, via_component, cx, cy + dy, avail_width, avail_extend)


def transformer_concentric_secondary(
    width: float = 3.0,
    space: float = 3.1,
    diameter: float = 50.0,
    layer_metal: gt.LayerSpec = "M2",
    layer_jumper: gt.LayerSpec = "M1",
    via_size: float = 3.0,
    via: gt.ComponentSpecOrComponent = "via1",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Single-turn octagonal coil, the secondary of transformer_concentric.

    The two leads jump to a lower metal (layer_jumper) right where
    they meet the coil body, so the leads can be routed straight out
    past an outer coil without shorting it.

    Args:
        width: Metal trace width in micrometers.
        space: Space between the coil and the leads/gap, in micrometers.
        diameter: Coil diameter in micrometers.
        layer_metal: Layer for the coil body.
        layer_jumper: Layer for the two leads (must be via-connectable to layer_metal).
        via_size: Side length of the square via_stack junction pad, in micrometers. via_stack() requires this to be large enough to enclose at least one via square with its enclosure margin — too small raises a ValueError from via_stack() itself.
        via: via ComponentSpec connecting layer_jumper <-> layer_metal.

    Returns:
        Component with ports P1, P2 on layer_jumper.

    Notes:
        A one-turn octagonal coil of `diameter`, the `transformer_concentric`
        secondary: its two leads dropped to `layer_jumper` at the coil's bottom gap
        and joined to the coil by a `via_stack`, so they pass under an outer coil.
        Ports `e1`/`e2` are the coil's ends on `layer_metal`, `P1`/`P2` the leads'
        feet on `layer_jumper`.
    """
    w, s, d = width, space, diameter
    r = d / 2 + s
    centre_y = 3 * r
    eighth = math.radians(45)
    points = [(s / 2, centre_y - r * math.cos(eighth / 2))]
    for i in range(-2, 6):
        angle = i * eighth + eighth / 2
        points.append((r * math.cos(angle), r * math.sin(angle) + centre_y))
    points.append((-s / 2, centre_y - r * math.cos(eighth / 2)))
    gap_y = centre_y - r * math.cos(eighth / 2)
    c = gf.Component("transformer_concentric_secondary")
    start = round(
        math.degrees(
            math.atan2(points[1][1] - points[0][1], points[1][0] - points[0][0])
        ),
        6,
    )
    end = round(
        math.degrees(
            math.atan2(points[-1][1] - points[-2][1], points[-1][0] - points[-2][0])
        ),
        6,
    )
    sweep(
        c,
        points,
        metal_routing(width=w, layer=layer_metal),
        start,
        end,
        ports=("e1", "e2"),
    )
    length = 2 * r + s
    lead = gf.get_cell(rectangle)(size=(s, length), layer=layer_jumper)
    (c << lead).move((-s - s / 2, 0))
    (c << lead).move((s - s / 2, 0))
    electrical_port(c, "P1", -s, s, 270, s, get_layer(layer_jumper))
    electrical_port(c, "P2", s, s, 270, s, get_layer(layer_jumper))
    one = gf.get_cell(via)()
    enclosure = one.info["enclosure"]
    for cx in (-s, s):
        for layer in (layer_jumper, layer_metal):
            c.add_rectangle(
                get_layer(layer),
                cx - via_size / 2,
                gap_y - via_size / 2,
                cx + via_size / 2,
                gap_y + via_size / 2,
            )
        _add_via_array(
            c, one, cx, gap_y, via_size - 2 * enclosure, via_size - 2 * enclosure
        )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def symmetric_transformer(
    d_out: float = 150.0,
    N1: int = 2,
    N2: int = 3,
    sides: int = 8,
    width: float = 7.0,
    spacing: float = 2.0,
    center_tap_primary: bool = False,
    center_tap_secondary: bool = False,
    via_extent: float | None = 0.0,
    port_spacing: float | None = 0.0,
    resistance: float = 0.5777,
    inductance: float = 33.303e-12,
    add_pgs: bool = False,
    pgs_diameter: float = 180.0,
    pgs_width: float = 4.0,
    pgs_spacing: float = 2.0,
    layer_winding: gt.LayerSpec = "M3",
    layer_underpass: gt.LayerSpec = "M2",
    layers_pgs: Sequence[gt.LayerSpec] = ("M1",),
    via: gt.ComponentSpecOrComponent = "via2",
) -> gf.Component:
    """Symmetric (interleaved) transformer.

    Two interleaved windings (primary: N1 turns, secondary: N2 turns) share
    the same octagonal spiral, alternating turn-by-turn. Crossings are
    routed on layer_underpass wherever a turn boundary needs to jump
    between quadrants; bridges wire together the top/bottom/left/right
    quadrant segments directly on layer_winding.

    Args:
        d_out: Outer diameter of the winding structure, in micrometers.
        N1: Number of turns in the primary winding.
        N2: Number of turns in the secondary winding.
        sides: Number of polygon sides per full turn (8 = octagonal). Must be a multiple of 4 (quadrant angle lists use sides // 4).
        width: Metal trace width in micrometers.
        spacing: Gap between adjacent turns in micrometers.
        center_tap_primary: When True, add a center-tap bridge (and CT1 or CT2 port, depending on parity) for the primary winding.
        center_tap_secondary: When True, add a center-tap bridge (and CT1 or CT2 port, depending on parity) for the secondary winding.
        via_extent: Length crossing/bridge routes extend past their crossing box on layer_underpass, and the box size used to size the crossing/centertap via arrays. If None, it's derived from the chosen via's own geometry the same way spiral_inductor and symmetric_inductor derive their "extend" value.
        port_spacing: Horizontal spacing of the differential port pairs.
        resistance: Series resistance in ohms, stored as metadata only.
        inductance: Inductance in henries, stored as metadata only.
        add_pgs: When True, add a patterned ground shield on layers_pgs.
        pgs_diameter: Bounding size D of the ground shield square, in micrometers.
        pgs_width: Strip width w of each ground shield finger, in micrometers.
        pgs_spacing: Gap s between adjacent ground shield fingers, in micrometers.
        layer_winding: Metal layer for the main winding (top metal).
        layer_underpass: Metal layer for crossings and center-tap bridges (one layer below layer_winding).
        layers_pgs: Layers on which the patterned ground shield is drawn, kept separate from both layer_winding and layer_underpass
        via: via ComponentSpec connecting winding <-> crossing/centertap.

    Returns:
        Component with 4-6 ports:
          P1+ / P1-  ->  primary differential terminals   (bottom, layer_winding)
          P2+ / P2-  ->  secondary differential terminals (top, layer_winding)
          CT1        ->  present if a center tap lands on the bottom side
          CT2        ->  present if a center tap lands on the top side

    Notes:
        A symmetric (interleaved) transformer: two windings (primary `N1` turns,
        secondary `N2`) sharing one octagonal spiral, alternating turn by turn.
        A turn boundary that jumps between quadrants is routed on
        `layer_underpass`; the top/bottom/left/right quadrant segments are bridged
        directly on `layer_winding`. Ports `P1+`/`P1-` (primary, bottom) and
        `P2+`/`P2-` (secondary, top), plus `CT1`/`CT2` when a centre tap lands on
        the bottom or top side; vias connect the winding to the crossings (the
        `via` is gdsfactory9's `via2`).
    """
    c = gf.Component("symmetric_transformer")
    root2 = math.sqrt(2)

    via_component = gf.get_cell(via)()
    _via_w, via_h, via_enclosure, _via_pitch_x, via_pitch_y = _via_component_info(
        via_component
    )
    if via_extent:
        extend = via_extent
    else:
        via_spacing_y = via_pitch_y - via_h
        extend = 2 * (via_h + via_enclosure) + via_spacing_y

    ps = port_spacing or spacing

    n = N1 + N2
    n_min = min(N1, N2)
    n1_end = n - 1 if N1 > N2 else n - abs(N1 - N2) - 1
    n2_end = n - 1 if N1 < N2 else n - abs(N1 - N2) - 1
    v = width / math.cos(math.pi / sides)
    s = (spacing + width) / math.cos(math.pi / sides)
    r1_init = d_out / 2 / math.cos(math.pi / sides)

    ul, ur, ll, lr = [], [], [], []
    for i in range(sides // 4):
        t = (i + 0.5) * 2 / sides
        ul.append(math.pi * (0.5 + t))
        ur.append(math.pi * (0 + t))
        ll.append(math.pi * (1 + t))
        lr.append(math.pi * (1.5 + t))

    sep_total = width + spacing + (root2 - 1) * (2 * spacing + width)

    def rng(a: int, b: int | None = None) -> list[int]:
        return list(range(a)) if b is None else list(range(a, b))

    top_bridge, bot_bridge, top_crossing, bot_crossing = [], [], [], []
    if N2 % 2 == 0:
        top_bridge.append(n2_end)
        if N1 % 2 == 0:
            bot_bridge.append(n1_end)
            if N1 >= N2:
                top_crossing += [
                    w for w in rng(n) if w % 2 != 0 and 0 < w < n_min * 2 - 1
                ]
                top_crossing += [
                    w for w in rng(n) if w % 2 == 0 and n > w > n_min * 2 - 1
                ]
                bot_crossing += [w for w in rng(n) if w % 2 != 0 and w < n - 1]
            else:
                bot_crossing += [
                    w for w in rng(n) if w % 2 != 0 and 0 < w < n_min * 2 - 1
                ]
                bot_crossing += [
                    w for w in rng(n) if w % 2 == 0 and n > w > n_min * 2 - 1
                ]
                top_crossing += [w for w in rng(n) if w % 2 != 0 and w < n - 1]
        else:
            top_bridge.append(n1_end)
            top_crossing += [w for w in rng(n) if w % 2 != 0 and 0 < w < n_min * 2 - 1]
            top_crossing += [
                w for w in rng(n) if w % 2 == 0 and n - 1 > w > n_min * 2 - 1
            ]
            bot_crossing += [w for w in rng(n) if w % 2 != 0 and w < n]
    else:
        bot_bridge.append(n2_end)
        if N1 % 2 == 0:
            bot_bridge.append(n1_end)
            top_crossing += [w for w in rng(n) if w % 2 != 0 and 0 < w < n - 1]
            bot_crossing += [
                w for w in rng(n) if w % 2 == 0 and n - 1 > w > n_min * 2 - 1
            ]
            bot_crossing += [w for w in rng(n) if w % 2 != 0 and w < n_min * 2 - 1]
        else:
            top_bridge.append(n1_end)
            if N1 >= N2:
                top_crossing += [w for w in rng(n) if w % 2 != 0 and w < n - 1]
                bot_crossing += [w for w in rng(n) if w % 2 != 0 and w < n_min * 2 - 1]
                bot_crossing += [
                    w for w in rng(n) if w % 2 == 0 and n - 1 > w > n_min * 2 - 1
                ]
            else:
                top_crossing += [
                    w for w in rng(n) if w % 2 == 0 and n - 1 > w > n_min * 2 - 1
                ]
                top_crossing += [w for w in rng(n) if w % 2 != 0 and w < n_min * 2 - 1]
                bot_crossing += [w for w in rng(n) if w % 2 != 0 and w < n_min * 2]
                bot_crossing += [
                    w for w in rng(n) if w % 2 != 0 and n - 1 > w > n_min * 2 - 1
                ]
    lr_bridge = [w - 1 for w in rng(1, n + 1) if w > 2 * n_min]
    lr_crossing = [w - 1 for w in rng(1, n + 1) if w % 2 != 0 and w < 2 * n_min]

    def add_winding(points: Sequence[tuple[float, float]]) -> None:
        c.add_polygon(points, get_layer(layer_winding))

    def add_crossing(points: Sequence[tuple[float, float]]) -> None:
        c.add_polygon(points, get_layer(layer_underpass))

    via_centers_tct = []

    r1 = r1_init
    r2 = r1 - v
    for winding in range(n):
        all_angles = [ul, ll, ur, lr]
        for qi in range(4):
            angs = all_angles[qi]
            x_out = [r1 * math.cos(p) for p in angs]
            y_out = [r1 * math.sin(p) for p in angs]
            x_in = [r2 * math.cos(p) for p in angs]
            y_in = [r2 * math.sin(p) for p in angs]
            if qi == 0:
                y_out = [y_out[0], *y_out, sep_total / 2]
                y_in = [y_in[0], *y_in, sep_total / 2]
                x_out = [-sep_total / 2, *x_out, x_out[-1]]
                x_in = [-sep_total / 2, *x_in, x_in[-1]]
            elif qi == 1:
                y_out = [-sep_total / 2, *y_out, y_out[-1]]
                y_in = [-sep_total / 2, *y_in, y_in[-1]]
                x_out = [x_out[0], *x_out, -sep_total / 2]
                x_in = [x_in[0], *x_in, -sep_total / 2]
            elif qi == 2:
                y_out = [sep_total / 2, *y_out, y_out[-1]]
                y_in = [sep_total / 2, *y_in, y_in[-1]]
                x_out = [x_out[0], *x_out, sep_total / 2]
                x_in = [x_in[0], *x_in, sep_total / 2]
            else:
                y_out = [y_out[0], *y_out, -sep_total / 2]
                y_in = [y_in[0], *y_in, -sep_total / 2]
                x_out = [sep_total / 2, *x_out, x_out[-1]]
                x_in = [sep_total / 2, *x_in, x_in[-1]]
            add_winding(_zip([*x_out, *reversed(x_in)], [*y_out, *reversed(y_in)]))

        if winding in bot_bridge:
            h = -r2 * math.sin(math.pi * (0.5 - 1 / sides))
            add_winding(
                _zip(
                    [-sep_total / 2, sep_total / 2, sep_total / 2, -sep_total / 2],
                    [h, h, h - width, h - width],
                )
            )
        if winding in top_bridge:
            h = (r2 + v) * math.sin(math.pi * (0.5 - 1 / sides))
            add_winding(
                _zip(
                    [-sep_total / 2, sep_total / 2, sep_total / 2, -sep_total / 2],
                    [h, h, h - width, h - width],
                )
            )
        if winding in lr_bridge:
            h_r = (r2 + v) * math.sin(math.pi * (0.5 - 1 / sides))
            add_winding(
                _zip(
                    [h_r, h_r, h_r - width, h_r - width],
                    [-sep_total / 2, sep_total / 2, sep_total / 2, -sep_total / 2],
                )
            )
            h_l = -r2 * math.sin(math.pi * (0.5 - 1 / sides))
            add_winding(
                _zip(
                    [h_l, h_l, h_l - width, h_l - width],
                    [-sep_total / 2, sep_total / 2, sep_total / 2, -sep_total / 2],
                )
            )

        if winding in top_crossing:
            h = r1 * math.sin(math.pi * (0.5 - 1 / sides))
            add_crossing(
                _routing_geometric_45(
                    width, spacing, 0, h - width - spacing / 2, extend
                )
            )
            ct = _routing_geometric_45(width, spacing, 0, h - width - spacing / 2, 0)
            add_winding(_mirror_x(ct))
        if winding in bot_crossing:
            h = (-r2 + s) * math.sin(math.pi * (0.5 - 1 / sides))
            add_crossing(
                _routing_geometric_45(
                    width, spacing, 0, h - width - spacing / 2, extend
                )
            )
            ct = _routing_geometric_45(width, spacing, 0, h - width - spacing / 2, 0)
            add_winding(_mirror_x(ct))
        if winding in lr_crossing:
            h_r = r1 * math.sin(math.pi * (0.5 - 1 / sides))
            cr = _routing_geometric_45(
                width, spacing, 0, h_r - width - spacing / 2, extend
            )
            add_crossing([(y, x) for (x, y) in cr])
            cr = _routing_geometric_45(width, spacing, 0, h_r - width - spacing / 2, 0)
            add_winding([(-y, x) for (x, y) in cr])
            h_l = (-r2 + s) * math.sin(math.pi * (0.5 - 1 / sides))
            cr = _routing_geometric_45(
                width, spacing, 0, h_l - width - spacing / 2, extend
            )
            add_crossing([(y, x) for (x, y) in cr])
            cr = _routing_geometric_45(width, spacing, 0, h_l - width - spacing / 2, 0)
            add_winding([(-y, x) for (x, y) in cr])

        h_top = r1 * math.sin(math.pi * (0.5 - 1 / sides))
        h_bot = (-r2 + s) * math.sin(math.pi * (0.5 - 1 / sides))
        if winding in top_crossing:
            _via_array_at(
                c,
                via_component,
                -sep_total / 2 - width / 2,
                h_top - 3 * width / 2 - spacing,
                extend,
                width,
                via_enclosure,
            )
            _via_array_at(
                c,
                via_component,
                sep_total / 2 + width / 2,
                h_top - width / 2,
                extend,
                width,
                via_enclosure,
            )
        if winding in bot_crossing:
            _via_array_at(
                c,
                via_component,
                -sep_total / 2 - width / 2,
                h_bot - 3 * width / 2 - spacing,
                extend,
                width,
                via_enclosure,
            )
            _via_array_at(
                c,
                via_component,
                sep_total / 2 + width / 2,
                h_bot - width / 2,
                extend,
                width,
                via_enclosure,
            )
        if winding in lr_crossing:
            _via_array_at(
                c,
                via_component,
                h_bot - 3 * width / 2 - spacing,
                -sep_total / 2 - width / 2,
                extend,
                width,
                via_enclosure,
            )
            _via_array_at(
                c,
                via_component,
                h_bot - width / 2,
                sep_total / 2 + width / 2,
                extend,
                width,
                via_enclosure,
            )
            _via_array_at(
                c,
                via_component,
                h_top - 3 * width / 2 - spacing,
                -sep_total / 2 - width / 2,
                extend,
                width,
                via_enclosure,
            )
            _via_array_at(
                c,
                via_component,
                h_top - width / 2,
                sep_total / 2 + width / 2,
                extend,
                width,
                via_enclosure,
            )

        r1 -= s
        r2 -= s

    def add_ct(n_end: int, ends_bottom: bool) -> None:
        _ext = min(width, extend)
        if ends_bottom:
            x_ct = [-width / 2, -width / 2, width / 2, width / 2]
            y_ct = [
                -d_out / 2 + width - _ext,
                -d_out / 2 + (spacing + width) * n_end,
                -d_out / 2 + (spacing + width) * n_end,
                -d_out / 2 + width - _ext,
            ]
            x_ct1, y_ct1 = (
                0,
                -d_out / 2 + spacing * n_end + width * (n_end + 1) - width + _ext / 2,
            )
            x_ct2, y_ct2 = 0, -d_out / 2 + width / 2 + (width - _ext) / 2
        else:
            x_ct = [width / 2, width / 2, -width / 2, -width / 2]
            y_ct = [
                d_out / 2 - width + _ext,
                d_out / 2 - (spacing + width) * n_end,
                d_out / 2 - (spacing + width) * n_end,
                d_out / 2 - width + _ext,
            ]
            x_ct1, y_ct1 = (
                0,
                d_out / 2 - spacing * n_end - width * (n_end + 1) + width - _ext / 2,
            )
            x_ct2, y_ct2 = 0, d_out / 2 - width / 2 - (width - _ext) / 2
        if n_end > 1:
            via_centers_tct.append((x_ct1, y_ct1))
            via_centers_tct.append((x_ct2, y_ct2))
            xvp1 = [
                x_ct1 - width / 2,
                x_ct1 - width / 2,
                x_ct1 + width / 2,
                x_ct1 + width / 2,
            ]
            yvp1 = [
                y_ct1 - _ext / 2,
                y_ct1 + _ext / 2,
                y_ct1 + _ext / 2,
                y_ct1 - _ext / 2,
            ]
            xvp2 = [
                x_ct2 - width / 2,
                x_ct2 - width / 2,
                x_ct2 + width / 2,
                x_ct2 + width / 2,
            ]
            yvp2 = [
                y_ct2 - _ext / 2,
                y_ct2 + _ext / 2,
                y_ct2 + _ext / 2,
                y_ct2 - _ext / 2,
            ]
            add_winding(_zip(xvp1, yvp1))
            add_crossing(_zip(xvp1, yvp1))
            add_crossing(_zip(xvp2, yvp2))
            if n_end > 2:
                add_crossing(_zip(x_ct, y_ct))
                add_crossing(_zip(xvp1, yvp1))
                add_crossing(_zip(xvp2, yvp2))
            else:
                add_crossing(_zip(x_ct, y_ct))
        else:
            add_winding(_zip(x_ct, y_ct))

    if center_tap_primary:
        add_ct(n1_end, N1 % 2 == 0)
    if center_tap_secondary:
        add_ct(n2_end, N2 % 2 != 0)

    has_bottom_ct = (center_tap_primary and N1 % 2 == 0) or (
        center_tap_secondary and N2 % 2 != 0
    )
    has_top_ct = (center_tap_primary and N1 % 2 != 0) or (
        center_tap_secondary and N2 % 2 == 0
    )
    bpx = ps + width if has_bottom_ct else (ps + width) / 2
    tpx = ps + width if has_top_ct else (ps + width) / 2

    x_port_b = [
        -sep_total / 2,
        -bpx + width / 2,
        -bpx + width / 2,
        -bpx - width / 2,
        -bpx - width / 2,
        -sep_total / 2,
    ]
    y_port_b = [
        -d_out / 2 + width,
        -d_out / 2 + width,
        -d_out / 2 - width,
        -d_out / 2 - width,
        -d_out / 2,
        -d_out / 2,
    ]
    if has_bottom_ct:
        add_winding(
            _zip(
                [-width / 2, -width / 2, width / 2, width / 2],
                [
                    -d_out / 2 - width,
                    -d_out / 2 + width,
                    -d_out / 2 + width,
                    -d_out / 2 - width,
                ],
            )
        )
    add_winding(_zip(x_port_b, y_port_b))
    add_winding(_zip([-x for x in x_port_b], y_port_b))

    x_port_t = [
        -sep_total / 2,
        -tpx + width / 2,
        -tpx + width / 2,
        -tpx - width / 2,
        -tpx - width / 2,
        -sep_total / 2,
    ]
    y_port_t = [
        -d_out / 2 + width,
        -d_out / 2 + width,
        -d_out / 2 - width,
        -d_out / 2 - width,
        -d_out / 2,
        -d_out / 2,
    ]
    if has_top_ct:
        add_winding(
            _zip(
                [-width / 2, -width / 2, width / 2, width / 2],
                [
                    d_out / 2 + width,
                    d_out / 2 - width,
                    d_out / 2 - width,
                    d_out / 2 + width,
                ],
            )
        )
    add_winding(_zip(x_port_t, [-y for y in y_port_t]))
    add_winding(_zip([-x for x in x_port_t], [-y for y in y_port_t]))

    ext_ct = min(width, extend)
    for cx, cy in via_centers_tct:
        _add_via_array(
            c,
            via_component,
            cx,
            cy,
            width - 2 * via_enclosure,
            ext_ct - 2 * via_enclosure,
        )

    bot_y = -d_out / 2 - width
    top_y = d_out / 2 + width
    lay = get_layer(layer_winding)
    electrical_port(c, "P1+", -bpx, bot_y, 270, width, lay)
    electrical_port(c, "P1-", bpx, bot_y, 270, width, lay)
    electrical_port(c, "P2+", -tpx, top_y, 90, width, lay)
    electrical_port(c, "P2-", tpx, top_y, 90, width, lay)
    if has_bottom_ct:
        electrical_port(c, "CT1", 0, bot_y, 270, width, lay)
    if has_top_ct:
        electrical_port(c, "CT2", 0, top_y, 90, width, lay)

    if add_pgs:
        for layer in layers_pgs:
            for strip in _pgs(pgs_diameter, pgs_width, pgs_spacing):
                c.add_polygon(strip, get_layer(layer))

    c.info["resistance"] = resistance
    c.info["inductance"] = inductance
    c.info["model"] = "symmetric_transformer"
    c.info["turns_primary"] = N1
    c.info["turns_secondary"] = N2
    c.info["width"] = width
    c.info["spacing"] = spacing
    c.info["diameter"] = d_out
    c.info["center_tap_primary"] = center_tap_primary
    c.info["center_tap_secondary"] = center_tap_secondary
    return c


def _stacked_half(
    c: gf.Component,
    *,
    N: int,
    center_tap: bool,
    d_out: float,
    sides: int,
    width: float,
    spacing: float,
    R1_start: float,
    extend: float,
    ps: float,
    winding_layer: gt.LayerSpec,
    crossing_layer: gt.LayerSpec,
    via_component: gf.Component,
    via_enclosure: float,
    sign: int,
    port_prefix: str,
) -> None:
    """One winding half of a stacked transformer, drawn onto `c` (gdsfactory9's
    `_stacked_half`). `sign=+1` places it at the bottom, `-1` flips every y."""
    pi = math.pi
    root2 = math.sqrt(2)
    v = width / math.cos(pi / sides)
    s = (spacing + width) / math.cos(pi / sides)
    sep_total = width + spacing + (root2 - 1) * (2 * spacing + width)

    n_half = sides // 2
    left_angles = [pi * (0.5 + (i + 0.5) * 2 / sides) for i in range(n_half)]
    right_angles = [pi * (-0.5 + (i + 0.5) * 2 / sides) for i in range(n_half)]
    winding = get_layer(winding_layer)
    crossing = get_layer(crossing_layer)

    def add_w(points: Sequence[tuple[float, float]]) -> None:
        c.add_polygon(_map_y(points, lambda y: sign * y), winding)

    def add_c(points: Sequence[tuple[float, float]]) -> None:
        c.add_polygon(_map_y(points, lambda y: sign * y), crossing)

    r1 = R1_start
    r2 = r1 - v
    for turn in range(N):
        for angles, left in ((left_angles, True), (right_angles, False)):
            x_out = [r1 * math.cos(p) for p in angles]
            y_out = [r1 * math.sin(p) for p in angles]
            x_in = [r2 * math.cos(p) for p in angles]
            y_in = [r2 * math.sin(p) for p in angles]
            if turn == N - 1:
                if left:
                    if N % 2 == 0:
                        x_out = [-sep_total / 2, *x_out, 0]
                        x_in = [-sep_total / 2, *x_in, 0]
                    else:
                        x_out = [0, *x_out, -sep_total / 2]
                        x_in = [0, *x_in, -sep_total / 2]
                else:
                    if N % 2 == 0:
                        x_out = [0, *x_out, sep_total / 2]
                        x_in = [0, *x_in, sep_total / 2]
                    else:
                        x_out = [sep_total / 2, *x_out, 0]
                        x_in = [sep_total / 2, *x_in, 0]
            else:
                sgn = -1 if left else 1
                x_out = [sgn * sep_total / 2, *x_out, sgn * sep_total / 2]
                x_in = [sgn * sep_total / 2, *x_in, sgn * sep_total / 2]
            y_out = [y_out[0], *y_out, y_out[-1]]
            y_in = [y_in[0], *y_in, y_in[-1]]
            add_w(_zip([*x_out, *reversed(x_in)], [*y_out, *reversed(y_in)]))

        if turn != N - 1:
            if turn % 2 == 0:
                h = r1 * math.sin(pi * (0.5 - 1 / sides))
            else:
                h = (-r2 + s) * math.sin(pi * (0.5 - 1 / sides))
            add_c(
                _routing_geometric_45(
                    width, spacing, 0, h - width - spacing / 2, extend
                )
            )
            add_w(
                _mirror_x(
                    _routing_geometric_45(width, spacing, 0, h - width - spacing / 2, 0)
                )
            )
            for cx, cy in [
                (-sep_total / 2 - width / 2, h - 3 * width / 2 - spacing),
                (sep_total / 2 + width / 2, h - width / 2),
            ]:
                dx = math.copysign(1, cx) * (extend - width) / 2
                _add_via_array(
                    c,
                    via_component,
                    cx + dx,
                    sign * cy,
                    extend - 2 * via_enclosure,
                    width - 2 * via_enclosure,
                )
        r1 -= s
        r2 -= s

    ct_port_layer = winding_layer
    if center_tap:
        x_ct = [-width / 2, -width / 2, width / 2, width / 2]
        top = d_out / 2 - spacing * (N - 1) - width * (N - 1)
        if N % 2 != 0:
            if N <= 2:
                y_ct = [-d_out / 2, top, top, -d_out / 2]
            else:
                y_ct = [
                    -d_out / 2 + width - extend,
                    top - extend,
                    top - extend,
                    -d_out / 2 + width - extend,
                ]
        else:
            if N <= 2:
                y_ct = [-d_out / 2, -top, -top, -d_out / 2]
            else:
                y_ct = [
                    -d_out / 2 + width - extend,
                    -top,
                    -top,
                    -d_out / 2 + width - extend,
                ]
        if N <= 2:
            add_w(_zip(x_ct, y_ct))
        else:
            ct_port_layer = crossing_layer
            add_c(_zip(x_ct, y_ct))
            if N % 2 != 0:
                x_ct1, y_ct1 = 0, top - extend / 2
                x_ct2, y_ct2 = 0, -d_out / 2 + width / 2 + (width - extend) / 2
            else:
                x_ct1, y_ct1 = (
                    0,
                    -d_out / 2 + spacing * (N - 1) + width * N - width + extend / 2,
                )
                x_ct2, y_ct2 = 0, -d_out / 2 + width - extend / 2
            for xc, yc in [(x_ct1, y_ct1), (x_ct2, y_ct2)]:
                add_w(
                    _zip(
                        [
                            xc - width / 2,
                            xc - width / 2,
                            xc + width / 2,
                            xc + width / 2,
                        ],
                        [
                            yc - extend / 2,
                            yc + extend / 2,
                            yc + extend / 2,
                            yc - extend / 2,
                        ],
                    )
                )
                add_c(
                    _zip(
                        [
                            xc - width / 2,
                            xc - width / 2,
                            xc + width / 2,
                            xc + width / 2,
                        ],
                        [
                            yc - extend / 2,
                            yc + extend / 2,
                            yc + extend / 2,
                            yc - extend / 2,
                        ],
                    )
                )
                _add_via_array(
                    c,
                    via_component,
                    xc,
                    sign * yc,
                    width - 2 * via_enclosure,
                    extend - 2 * via_enclosure,
                )

    pxo = ps + width if center_tap else (ps + width) / 2
    x_port = [
        -sep_total / 2,
        -pxo + width / 2,
        -pxo + width / 2,
        -pxo - width / 2,
        -pxo - width / 2,
        -sep_total / 2,
    ]
    y_port = [
        -d_out / 2 + width,
        -d_out / 2 + width,
        -d_out / 2 - width,
        -d_out / 2 - width,
        -d_out / 2,
        -d_out / 2,
    ]
    if center_tap:
        add_w(
            _zip(
                [-width / 2, -width / 2, width / 2, width / 2],
                [
                    -d_out / 2 - width,
                    -d_out / 2 + width,
                    -d_out / 2 + width,
                    -d_out / 2 - width,
                ],
            )
        )
    add_w(_zip(x_port, y_port))
    add_w(_zip([-x for x in x_port], y_port))
    port_marker_y = sign * (-d_out / 2 - width)
    orientation = 270.0 if sign > 0 else 90.0
    electrical_port(
        c, f"{port_prefix}+", -pxo, port_marker_y, orientation, width, winding
    )
    electrical_port(
        c, f"{port_prefix}-", pxo, port_marker_y, orientation, width, winding
    )
    if center_tap:
        electrical_port(
            c,
            f"CT_{port_prefix}",
            0,
            port_marker_y,
            orientation,
            width,
            get_layer(ct_port_layer),
        )


def stacked_transformer(
    d_out: float = 150.0,
    N1: int = 3,
    N2: int = 3,
    sides: int = 8,
    width: float = 10.0,
    spacing: float = 2.0,
    center_tap_primary: bool = False,
    center_tap_secondary: bool = False,
    via_extent: float | None = 0.0,
    port_spacing: float | None = 0.0,
    via_primary: gt.ComponentSpecOrComponent = "via3",
    via_secondary: gt.ComponentSpecOrComponent = "via1",
    resistance: float = 0.5777,
    inductance: float = 33.303e-12,
    add_pgs: bool = False,
    pgs_diameter: float = 180.0,
    pgs_width: float = 4.0,
    pgs_spacing: float = 2.0,
    layer_winding_primary: gt.LayerSpec = "M4",
    layer_crossing_primary: gt.LayerSpec = "M3",
    layer_winding_secondary: gt.LayerSpec = "M2",
    layer_crossing_secondary: gt.LayerSpec = "M1",
    layers_pgs: Sequence[gt.LayerSpec] = (),
) -> gf.Component:
    """Stacked transformer.

    The primary winding sits on layer_winding_primary with
    its crossings on layer_crossing_primary (connected by via_primary);
    the secondary winding sits on layer_winding_secondary with its
    crossings on layer_crossing_secondary (connected by via_secondary),
    mirrored to sit on the opposite side of d_out so the two windings
    stack vertically over the same footprint.

    LAYER STACK: this gdsfactory9 generic PDK only has 3 real metals
    (M1/M2/M3). A fully isolated stacked transformer needs 4 independent
    metals (primary winding, primary crossing, secondary winding,
    secondary crossing), so the defaults here use an EXTRA, non-native
    4th metal registered via gf.kcl.layer() at import time (M4_LAYER,
    layer (53, 0)) with its own via (via3(), VIA3_LAYER, layer (48, 0))
    connecting it to M3. This gives full primary/secondary isolation by
    default:
        layer_winding_primary=M4_LAYER, layer_crossing_primary="M3", via_primary=via3
        layer_winding_secondary="M2",   layer_crossing_secondary="M1", via_secondary="via1"

    M4_LAYER/VIA3_LAYER are valid GDS layers but are NOT part of this PDK's real,
    fabricatable metal stack. If you need this component to be simulation-ready
    (Palace/gsim meshing) ortape-out-accurate, call get_extended_layer_stack()
    instead of the PDK's default stack, e.g. sim.set_stack(stack=get_extended_layer_stack()).

    If your ACTUAL target PDK has a genuine 4th metal, pass its real
    layer name/via in place of M4_LAYER/via3 instead of relying on this
    synthetic one.

    layers_pgs defaults to an empty tuple: even with M4 in play, all of
    M1/M2/M3/M4 are live signal layers in the default configuration, so
    there's still no obviously-safe spare metal for a patterned ground
    shield — pass an explicit LayerSpecs of your own (accepting whatever
    coupling that implies) if you need one anyway.

    Args:
        d_out: Outer diameter of each winding, in micrometers.
        N1: Number of turns in the primary winding.
        N2: Number of turns in the secondary winding.
        sides: Number of polygon sides per full turn (8 = octagonal).
        width: Metal trace width in micrometers.
        spacing: Gap between adjacent turns in micrometers.
        center_tap_primary: When True, add a center-tap bridge and CT_P port to the primary winding.
        center_tap_secondary: When True, add a center-tap bridge and CT_S port to the secondary winding.
        via_extent: Length crossing routes extend past their crossing box, and the box size used to size the crossing/centertap via arrays, for both halves. If None, it's derived independently for each half from that half's own via geometry (same derivation spiral_inductor/symmetric_inductor use).
        port_spacing: Horizontal spacing of both differential port pairs. Defaults to spacing.
        via_primary: via ComponentSpec connecting layer_winding_primary <-> layer_crossing_primary.
        via_secondary: via ComponentSpec connecting layer_winding_secondary <-> layer_crossing_secondary.
        resistance: Series resistance in ohms, stored as metadata only.
        inductance: Inductance in henries, stored as metadata only.
        add_pgs: When True, add a patterned ground shield on layers_pgs. See the layer-stack caveat above before enabling this.
        pgs_diameter: Bounding size D of the ground shield square, in micrometers.
        pgs_width: Strip width w of each ground shield finger, in micrometers.
        pgs_spacing: Gap s between adjacent ground shield fingers, in micrometers.
        layer_winding_primary: Metal layer for the primary winding.
        layer_crossing_primary: Metal layer for the primary crossings.
        layer_winding_secondary: Metal layer for the secondary winding.
        layer_crossing_secondary: Metal layer for the secondary crossings.
        layers_pgs: Layers on which the patterned ground shield is drawn.

    Returns:
        Component with 4-6 ports:
          P+ / P-    ->  primary differential terminals   (layer_winding_primary)
          S+ / S-    ->  secondary differential terminals (layer_winding_secondary)
          CT_P       ->  present if center_tap_primary=True
          CT_S       ->  present if center_tap_secondary=True

    Notes:
        A stacked transformer: two windings over the same footprint, the primary
        on `layer_winding_primary` (M4 by default) and the secondary on
        `layer_winding_secondary`, each with its crossings on the next layer down
        and a via array at every crossing. Ports `P+`/`P-` and `S+`/`S-`, plus
        `CT_P`/`CT_S` when a centre tap is asked for.
    """
    c = gf.Component("stacked_transformer")
    ps = port_spacing or spacing
    r1_init = d_out / 2 / math.cos(math.pi / sides)

    via_primary = gf.get_component(via_primary)
    _, via_p_h, via_p_enclosure, _, via_p_pitch_y = _via_component_info(via_primary)
    extend_primary = via_extent or 2 * (via_p_h + via_p_enclosure) + (
        via_p_pitch_y - via_p_h
    )

    via_secondary = gf.get_component(via_secondary)
    _, via_s_h, via_s_enclosure, _, via_s_pitch_y = _via_component_info(via_secondary)
    extend_secondary = via_extent or 2 * (via_s_h + via_s_enclosure) + (
        via_s_pitch_y - via_s_h
    )

    _stacked_half(
        c,
        N=N1,
        center_tap=center_tap_primary,
        d_out=d_out,
        sides=sides,
        width=width,
        spacing=spacing,
        R1_start=r1_init,
        extend=extend_primary,
        ps=ps,
        winding_layer=layer_winding_primary,
        crossing_layer=layer_crossing_primary,
        via_component=via_primary,
        via_enclosure=via_p_enclosure,
        sign=1,
        port_prefix="P",
    )
    _stacked_half(
        c,
        N=N2,
        center_tap=center_tap_secondary,
        d_out=d_out,
        sides=sides,
        width=width,
        spacing=spacing,
        R1_start=r1_init,
        extend=extend_secondary,
        ps=ps,
        winding_layer=layer_winding_secondary,
        crossing_layer=layer_crossing_secondary,
        via_component=via_secondary,
        via_enclosure=via_s_enclosure,
        sign=-1,
        port_prefix="S",
    )

    if add_pgs:
        if not layers_pgs:
            raise ValueError("add_pgs=True but layers_pgs is empty")
        for layer in layers_pgs:
            for strip in _pgs(pgs_diameter, pgs_width, pgs_spacing):
                c.add_polygon(strip, get_layer(layer))

    c.info["resistance"] = resistance
    c.info["inductance"] = inductance
    c.info["model"] = "stacked_transformer"
    c.info["turns_primary"] = N1
    c.info["turns_secondary"] = N2
    c.info["width"] = width
    c.info["spacing"] = spacing
    c.info["diameter"] = d_out
    c.info["center_tap_primary"] = center_tap_primary
    c.info["center_tap_secondary"] = center_tap_secondary
    return c


def via3(
    size: tuple[float, float] = (0.7, 0.7), enclosure: float = 1.0, pitch: float = 2.0
) -> gf.Component:
    """Via connecting M3 <-> M4, mirroring via1/via2/viac's shape (0.7x0.7um squares, 1um enclosure, 2um pitch) but on VIA3_LAYER.

    Only meaningful once M4 also has real z-geometry — see
    get_extended_layer_stack() for the matching LayerStack entry.

    Args:
        size: (width, height) of the via square, in um.
        enclosure: metal enclosure around the via, in um.
        pitch: via array pitch, in um.

    Notes:
        A via on `VIA3` (M3 to M4), centred on the origin, recording its size,
        `enclosure` and `pitch` in `info` for `stacked_transformer`'s via arrays.
    """
    size_x, size_y = size
    c = gf.Component("via3")
    c.add_rectangle(get_layer("VIA3"), -size_x / 2, -size_y / 2, size_x / 2, size_y / 2)
    c.info["xsize"] = size_x
    c.info["ysize"] = size_y
    c.info["enclosure"] = enclosure
    c.info["column_pitch"] = pitch
    c.info["row_pitch"] = pitch
    return c


@stub(reason="needs: port")
def get_extended_layer_stack(*args: object, **kwargs: object) -> None:
    """gdsfactory9's extended layer stack for the analog cells."""
