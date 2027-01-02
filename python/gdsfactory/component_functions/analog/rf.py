"""Layout geometry for RF transmission lines and couplers."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import xsections

__all__ = [
    "branch_line_coupler",
    "coplanar_waveguide",
    "cpw_t_loaded",
    "cpw_via_transition",
    "microstrip_straight",
]


def _zero_length(xs: gf.CrossSection, names: tuple[str, str]) -> gf.Component:
    # A collapsed path has no faces for the extruder to attach ports to.
    c = gf.Component()
    c.add_port(names[0], 0, 0, 180, xs)
    c.add_port(names[1], 0, 0, 0, xs)
    return c


def coplanar_waveguide(
    length: float = 800.0,
    signal_width: float = 20.0,
    ground_width: float = 40.0,
    gap: float = 15.0,
    layer: gt.LayerSpec = "M3",
    port_names: tuple[str, str] = ("e1", "e2"),
) -> gf.Component:
    """Draw a straight coplanar waveguide centered at the origin.

    Args:
        length: Length of all three traces in micrometers.
        signal_width: Width of the center trace in micrometers.
        ground_width: Width of each outer trace in micrometers.
        gap: Signal-to-ground clearance in micrometers, at least one grid unit.
        layer: Layer of the three traces.
        port_names: Electrical port names in west-to-east order.
    """
    xs = xsections.cpw_with_grounds(signal_width, ground_width, gap, layer)
    if length == 0:
        return _zero_length(xs, port_names)
    path = gf.path.straight(length).move((-length / 2, 0))
    return gf.path.extrude(path, xs, ports={0: port_names})


def microstrip_straight(
    length: float = 1000.0,
    width: float = 14.0,
    ground_margin: float = 20.0,
    signal_layer: gt.LayerSpec = "M3",
    ground_layer: gt.LayerSpec | None = "M1",
) -> gf.Component:
    """Draw a straight microstrip over a rectangular ground plane.

    Args:
        length: Signal trace length in micrometers.
        width: Signal trace width in micrometers.
        ground_margin: Ground plane overhang beyond each edge in micrometers.
        signal_layer: Signal trace layer.
        ground_layer: Ground plane layer, or None for a shared external plane.
    """
    xs = xsections.microstrip(width, ground_margin, signal_layer, ground_layer)
    if length == 0:
        c = _zero_length(xs, ("e1", "e2"))
        if ground_layer is not None and ground_margin:
            half = width / 2 + ground_margin
            c.add_rectangle(ground_layer, -ground_margin, -half, ground_margin, half)
        return c
    return gf.path.extrude(
        gf.path.straight(length),
        xs,
        ports={0: ("e1", "e2")},
        insets={1: (-ground_margin, -ground_margin)}
        if ground_layer is not None
        else None,
    )


def cpw_via_transition(
    metal_lengths: tuple[float, float, float] = (100.0, 50.0, 300.0),
    metal_layers: tuple[gt.LayerSpec, gt.LayerSpec, gt.LayerSpec] = ("M3", "M2", "M1"),
    via_layers: tuple[gt.LayerSpec, gt.LayerSpec] = ("VIA2", "VIA1"),
    via_sizes: tuple[float, float] = (0.9, 0.42),
    via_spacings: tuple[float, float] = (1.06, 0.42),
    via_enclosures: tuple[float, float] = (0.5, 0.42),
    via_columns: tuple[int, int] = (2, 4),
    via_rows: tuple[int, int] = (10, 10),
    signal_width: float = 20.0,
    ground_width: float = 40.0,
    gap: float = 15.0,
    port_names: tuple[str, str] = ("e1", "e2"),
) -> gf.Component:
    """Draw three CPW traces stepping down two metal levels and back up.

    Args:
        metal_lengths: Length of each level's straight section in micrometers.
        metal_layers: Routing layers in top-to-bottom order.
        via_layers: Via layers joining each successive pair of routing levels.
        via_sizes: Side lengths of the square vias in micrometers.
        via_spacings: Edge-to-edge spacings of the vias in micrometers.
        via_enclosures: Required metal enclosure of each array in micrometers.
        via_columns: Number of vias along the line at each transition.
        via_rows: Number of vias across each trace at each transition.
        signal_width: Width of the center trace in micrometers.
        ground_width: Width of each outer trace in micrometers.
        gap: Signal-to-ground clearance in micrometers, at least one grid unit.
        port_names: Electrical port names in west-to-east order.
    """
    xsections.check_cpw_gap(gap)
    arrays = tuple(
        (layer, size, size + spacing, enclosure, cols, rows)
        for layer, size, spacing, enclosure, cols, rows in zip(
            via_layers,
            via_sizes,
            via_spacings,
            via_enclosures,
            via_columns,
            via_rows,
            strict=True,
        )
    )
    pads = []
    for _, size, pitch, enclosure, cols, rows in arrays:
        if min(cols, rows) < 1:
            raise ValueError("Each via array needs at least one column and row")
        if (rows - 1) * pitch + size + 2 * enclosure > min(signal_width, ground_width):
            raise ValueError(
                "The via array and its enclosure must fit across each trace"
            )
        pads.append((cols - 1) * pitch + size + 2 * enclosure)

    top, middle, bottom = ((layer,) for layer in metal_layers)
    sections = (
        (metal_lengths[0], top, None),
        (pads[0], top + middle, arrays[0]),
        (metal_lengths[1], middle, None),
        (pads[1], middle + bottom, arrays[1]),
        (metal_lengths[2], bottom, None),
        (pads[1], bottom + middle, arrays[1]),
        (metal_lengths[1], middle, None),
        (pads[0], middle + top, arrays[0]),
        (metal_lengths[0], top, None),
    )
    half_length = sum(length for length, _, _ in sections) / 2
    c = gf.Component()
    ground_center = signal_width / 2 + gap + ground_width / 2
    x = -half_length
    for length, layers, array in sections:
        for y, width in (
            (0, signal_width),
            (ground_center, ground_width),
            (-ground_center, ground_width),
        ):
            for layer in layers:
                c.add_rectangle(layer, x, y - width / 2, x + length, y + width / 2)
            if array is not None:
                layer, size, pitch, enclosure, cols, rows = array
                ymin = y - ((rows - 1) * pitch + size) / 2
                for col in range(cols):
                    for row in range(rows):
                        x0 = x + enclosure + col * pitch
                        y0 = ymin + row * pitch
                        c.add_rectangle(layer, x0, y0, x0 + size, y0 + size)
        x += length
    for name, position, angle in zip(
        port_names, (-half_length, half_length), (180, 0), strict=True
    ):
        c.add_port(
            name,
            center=(position, 0),
            width=signal_width,
            orientation=angle,
            layer=metal_layers[0],
            port_type="electrical",
        )
    return c


def cpw_t_loaded(
    layer: gt.LayerSpec = "M3",
    gap: float = 21.0,
    signal_width: float = 100.0,
    ground_width: float = 300.0,
    teeth: int = 1,
    stem_width: float = 2.0,
    bar_width: float = 45.0,
    stem_height: float = 6.0,
    bar_height: float = 2.0,
    spacing: float = 5.0,
    port_length: float = 10.0,
    port_names: tuple[str, str] = ("e1", "e2"),
) -> gf.Component:
    """Draw a coplanar line with periodic T-shaped loading on signal and ground.

    Args:
        layer: Conductor layer.
        gap: Unloaded spacing in micrometers. Leave at least one grid unit
            of clearance between conductors, including any opposing loads.
        signal_width: Width of the unloaded center trace in micrometers.
        ground_width: Width of each unloaded outer trace in micrometers.
        teeth: Number of T shapes on each side of the center trace.
        stem_width: Width of each T stem in micrometers.
        bar_width: Width of each T bar in micrometers.
        stem_height: Length of each T stem into the gap in micrometers.
        bar_height: Thickness of each T bar in micrometers.
        spacing: Clearance between consecutive T bars in micrometers.
        port_length: Length of the unloaded launch at each end in micrometers.
        port_names: Electrical port names in west-to-east order.
    """
    xsections.check_cpw_gap(gap)
    if teeth and gap < 2 * (stem_height + bar_height) + gf.kcl.dbu:
        raise ValueError("Opposing T shapes must fit with clearance across each gap")
    c = gf.Component()
    length = teeth * (bar_width + spacing) + spacing + 2 * port_length
    midwidth = ground_width + gap + signal_width / 2
    trace_bottom = midwidth - signal_width / 2
    trace_top = midwidth + signal_width / 2
    lower_ground_top = trace_bottom - gap
    upper_ground_bottom = trace_top + gap
    c.add_rectangle(layer, 0, trace_bottom, length, trace_top)
    c.add_rectangle(layer, 0, lower_ground_top - ground_width, length, lower_ground_top)
    c.add_rectangle(
        layer, 0, upper_ground_bottom, length, upper_ground_bottom + ground_width
    )
    tooth = [
        (-stem_width / 2, 0),
        (stem_width / 2, 0),
        (stem_width / 2, stem_height),
        (bar_width / 2, stem_height),
        (bar_width / 2, stem_height + bar_height),
        (-bar_width / 2, stem_height + bar_height),
        (-bar_width / 2, stem_height),
        (-stem_width / 2, stem_height),
    ]
    for i in range(teeth):
        x_center = port_length + spacing + i * (bar_width + spacing) + bar_width / 2
        for edge, direction in (
            (trace_bottom, -1),
            (trace_top, 1),
            (lower_ground_top, 1),
            (upper_ground_bottom, -1),
        ):
            c.add_polygon(
                [(x_center + x, edge + direction * y) for x, y in tooth], layer=layer
            )
    c = gf.merge(c, layer=layer)
    for name, x, angle in zip(port_names, (0, length), (180, 0), strict=True):
        c.add_port(
            name,
            center=(x, midwidth),
            width=signal_width,
            orientation=angle,
            layer=layer,
            port_type="electrical",
        )
    return c


@gf.cell
def _branch_line_junction(
    width: float, width_coupled: float, signal_layer: gt.LayerSpec
) -> gf.Component:
    """Mitered junction with a feed, a wide arm and a narrow arm."""
    c = gf.Component()
    c.add_polygon(
        [
            (0, 0),
            (0, width),
            (2 * width - width_coupled, width),
            (width, width_coupled),
            (width, 0),
        ],
        layer=signal_layer,
    )
    for name, center, angle, span in (
        ("feed", (0, width / 2), 180, width),
        ("wide", (width, width_coupled / 2), 0, width_coupled),
        ("narrow", (width / 2, 0), 270, width),
    ):
        c.add_port(
            name,
            center=center,
            orientation=angle,
            width=span,
            layer=signal_layer,
            port_type="electrical",
        )
    return c


def branch_line_coupler(
    width: float = 10,
    width_coupled: float = 14,
    quarter_wave_length: float = 500,
    connection_length: float = 100,
    signal_layer: gt.LayerSpec = "M3",
    ground_layer: gt.LayerSpec = "M1",
    *,
    microstrip: gt.ComponentSpecOrComponent = "microstrip_straight",
    junction: gt.ComponentSpecOrComponent = "_branch_line_junction",
) -> gf.Component:
    """Draw a four-port branch-line coupler on a continuous ground plane.

    Args:
        width: Feed and narrow branch width in micrometers.
        width_coupled: Wide branch width in micrometers.
        quarter_wave_length: Nominal length of the quarter-wave branches in micrometers.
        connection_length: Length of each feed in micrometers.
        signal_layer: Layer of the four feed lines and their branches.
        ground_layer: Layer of the continuous ground plane.
    """
    if not width <= width_coupled <= 2 * width:
        raise ValueError("The wide branch must be between one and two feed widths")
    if quarter_wave_length <= width_coupled:
        raise ValueError("The quarter-wave length must exceed the wide branch width")

    c = gf.Component()
    right = quarter_wave_length + width
    top = -width
    bottom = top - (quarter_wave_length - width_coupled)
    corner = gf.get_cell(junction)(
        width=width, width_coupled=width_coupled, signal_layer=signal_layer
    )
    nw = c.add_ref(corner, x=0, y=top)
    ne = c.add_ref(corner, x=right, y=top, angle=180, reflection=True)
    se = c.add_ref(corner, x=right, y=bottom, angle=180)
    sw = c.add_ref(corner, x=0, y=bottom, reflection=True)

    plane = gf.Component()
    line = gf.get_cell(microstrip)

    def attach(start: gf.Port, length: float) -> gf.Port:
        margin = 3 * start.width
        if length == 0:
            # With no feed line, expose the junction itself and keep its ground pad.
            x, y = start.center
            half = start.width / 2 + margin
            plane.add_rectangle(
                ground_layer, x - margin, y - half, x + margin, y + half
            )
            return start
        trace = line(
            length=length,
            width=start.width,
            signal_layer=signal_layer,
            ground_layer=None,
        )
        ref = c.add_ref(trace)
        ref.connect("e1", start)
        plane.add_rectangle(
            ground_layer,
            ref.dxmin - margin,
            ref.dymin - margin,
            ref.dxmax + margin,
            ref.dymax + margin,
        )
        return ref["e2"]

    for a, b, arm in (
        (nw, ne, "wide"),
        (sw, se, "wide"),
        (nw, sw, "narrow"),
        (ne, se, "narrow"),
    ):
        start, target = a[arm], b[arm]
        end = attach(start, math.dist(start.center, target.center))
        # Both junctions are already placed; link the far end without moving either.
        c.record_route_connect(end, target)

    for i, node in enumerate((nw, ne, se, sw), start=1):
        end = attach(node["feed"], connection_length)
        c.add_port(f"e{i}", port=end)

    # Fill the interior of the ring as well as the strips below each line.
    ground = gf.merge(plane, layer=ground_layer)
    for polygon in ground.polygon_contours(ground_layer):
        c.add_polygon(polygon.exterior, layer=ground_layer)
    return c
