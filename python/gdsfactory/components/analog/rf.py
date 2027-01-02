"""Reusable RF component factories."""

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "branch_line_coupler",
    "coplanar_waveguide",
    "cpw_t_loaded",
    "cpw_via_transition",
    "microstrip_straight",
]


@gf.cell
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
    return cf.coplanar_waveguide(
        length=length,
        signal_width=signal_width,
        ground_width=ground_width,
        gap=gap,
        layer=layer,
        port_names=port_names,
    )


@gf.cell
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
    return cf.microstrip_straight(
        length=length,
        width=width,
        ground_margin=ground_margin,
        signal_layer=signal_layer,
        ground_layer=ground_layer,
    )


@gf.cell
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
    return cf.cpw_via_transition(
        metal_lengths=metal_lengths,
        metal_layers=metal_layers,
        via_layers=via_layers,
        via_sizes=via_sizes,
        via_spacings=via_spacings,
        via_enclosures=via_enclosures,
        via_columns=via_columns,
        via_rows=via_rows,
        signal_width=signal_width,
        ground_width=ground_width,
        gap=gap,
        port_names=port_names,
    )


@gf.cell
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
    return cf.cpw_t_loaded(
        layer=layer,
        gap=gap,
        signal_width=signal_width,
        ground_width=ground_width,
        teeth=teeth,
        stem_width=stem_width,
        bar_width=bar_width,
        stem_height=stem_height,
        bar_height=bar_height,
        spacing=spacing,
        port_length=port_length,
        port_names=port_names,
    )


@gf.cell
def branch_line_coupler(
    width: float = 10,
    width_coupled: float = 14,
    quarter_wave_length: float = 500,
    connection_length: float = 100,
    signal_layer: gt.LayerSpec = "M3",
    ground_layer: gt.LayerSpec = "M1",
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
    return cf.branch_line_coupler(
        width=width,
        width_coupled=width_coupled,
        quarter_wave_length=quarter_wave_length,
        connection_length=connection_length,
        signal_layer=signal_layer,
        ground_layer=ground_layer,
        microstrip="microstrip_straight",
        junction="_branch_line_junction",
    )
