"""quantum.flux_qubit: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.snap import snap_to_grid2x

__all__ = ["flux_qubit", "flux_qubit_asymmetric"]


def _snap_away(value: float) -> float:
    """Snap a length to the 1nm grid, ties away from zero. This is the rule the
    dbu boundary applies to a reference's move; it is not translation
    invariant, so an anchor must be snapped before a size is added to it."""
    scaled = value * 1000.0
    snapped = math.floor(scaled + 0.5) if scaled >= 0 else math.ceil(scaled - 0.5)
    return snapped / 1000.0


@gf.cell
def _flux_rect(
    layer: gt.LayerSpec, x0: float, y0: float, x1: float, y1: float
) -> gf.Component:
    """One of `flux_qubit`'s placed rectangles, as a **named** cell.

    gdsfactory9 builds each as a bare `rectangle` component; here a `gf.Component`
    would leave the loop's reference content-addressed.

    """
    c = gf.Component()
    c.add_rectangle(layer, x0, y0, x1, y1)
    return c


def _placed_rect(
    name: str,
    layer: gt.LayerSpec,
    anchor: tuple[float, float],
    size: tuple[float, float],
    _flux_rect: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A rectangle placed as gdsfactory9's `rectangle` then moved to `anchor`:
    gdsfactory9 snaps the size to the 2x grid, offsets the polygon by the
    *snapped* half-size, and snaps the move on the dbu grid (ties away from
    zero). Building the two raw corners instead drops a dbu where the size
    (0.095 -> 96 dbu) or the anchor lands off the grid.

    The rectangle is a **named** cell, so the loop's reference
    to it is a factory reference, not a content address; `name` survives only
    as the anchor's description.
    """
    dx, dy = snap_to_grid2x(size)
    hx, hy = _snap_away(size[0] / 2), _snap_away(size[1] / 2)
    ax, ay = _snap_away(anchor[0]), _snap_away(anchor[1])
    return gf.get_cell(_flux_rect)(
        layer,
        ax + hx - dx / 2,
        ay + hy - dy / 2,
        ax + hx + dx / 2,
        ay + hy + dy / 2,
    )


def flux_qubit(
    loop_width: float = 50.0,
    loop_height: float = 50.0,
    junction_width: float = 0.15,
    junction_height: float = 0.3,
    alpha_junction_width: float = 0.12,
    alpha_junction_height: float = 0.25,
    wire_width: float = 2.0,
    layer_metal: gt.LayerSpec = (1, 0),
    layer_junction: gt.LayerSpec = (2, 0),
    layer_alpha_junction: gt.LayerSpec = (3, 0),
    port_type: str = "electrical",
    *,
    _flux_rect: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Creates a flux qubit (persistent current qubit).

    A flux qubit consists of a superconducting loop interrupted by three Josephson junctions.
    Two junctions are identical (beta junctions) while the third is smaller (alpha junction)
    with roughly 0.5-0.8 times the critical current.

    Args:
        loop_width: Width of the superconducting loop in μm.
        loop_height: Height of the superconducting loop in μm.
        junction_width: Width of the beta Josephson junctions in μm.
        junction_height: Height of the beta Josephson junctions in μm.
        alpha_junction_width: Width of the alpha Josephson junction in μm.
        alpha_junction_height: Height of the alpha Josephson junction in μm.
        wire_width: Width of the superconducting wires in μm.
        layer_metal: Layer for the metal wires.
        layer_junction: Layer for the beta Josephson junctions.
        layer_alpha_junction: Layer for the alpha Josephson junction.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the flux qubit geometry.

    Notes:
        A flux qubit: a superconducting loop (a boolean ring) with three
        Josephson junctions and two flux-control lines. gdsfactory9 flattens the
        ring; here `gdsfactory.boolean` builds it directly.
    """
    metal, junction, alpha = (
        get_layer(layer_metal),
        get_layer(layer_junction),
        get_layer(layer_alpha_junction),
    )
    hw, hh = loop_width / 2, loop_height / 2

    def placed(
        name: str,
        layer: gt.LayerSpec,
        anchor: tuple[float, float],
        size: tuple[float, float],
    ) -> gf.Component:
        return _placed_rect(name, layer, anchor, size, _flux_rect)

    outer = placed("outer", metal, (-hw, -hh), (loop_width, loop_height))
    # gdsfactory's `inner_rect` is built with `centered=False`, so it shares the
    # outer rectangle's lower-left corner (both start at the origin before the
    # centering move); reproduce that, not a centred ring.
    inner = placed(
        "inner",
        metal,
        (-hw, -hh),
        (loop_width - 2 * wire_width, loop_height - 2 * wire_width),
    )
    loop = gf.boolean(outer, inner, layer1=metal, layer2=metal, layer=metal)
    gaps = (
        placed(
            "alpha_gap",
            metal,
            (-alpha_junction_width / 2 - 0.05, -hh - 0.05),
            (alpha_junction_width + 0.1, wire_width + 0.1),
        ),
        placed(
            "beta_gap_left",
            metal,
            (-hw - 0.05, -junction_height / 2 - 0.05),
            (wire_width + 0.1, junction_height + 0.1),
        ),
        placed(
            "beta_gap_right",
            metal,
            (hw - wire_width - 0.05, -junction_height / 2 - 0.05),
            (wire_width + 0.1, junction_height + 0.1),
        ),
    )
    for gap in gaps:
        loop = gf.boolean(loop, gap, layer1=metal, layer2=metal, layer=metal)
    for junction_component in (
        placed(
            "alpha_junction",
            alpha,
            (
                -alpha_junction_width / 2,
                -hh + wire_width / 2 - alpha_junction_height / 2,
            ),
            (alpha_junction_width, alpha_junction_height),
        ),
        placed(
            "beta_junction_left",
            junction,
            (-hw + wire_width / 2 - junction_width / 2, -junction_height / 2),
            (junction_width, junction_height),
        ),
        placed(
            "beta_junction_right",
            junction,
            (hw - wire_width / 2 - junction_width / 2, -junction_height / 2),
            (junction_width, junction_height),
        ),
        placed("control_line_left", metal, (-hw - 30, -1), (20.0, 2.0)),
        placed("control_line_right", metal, (hw + 10, -1), (20.0, 2.0)),
    ):
        loop << junction_component
    loop.flatten()
    loop.add_port(
        "flux_control_left", -hw - 40, 0, 180, gf.rect(metal, 2.0), port_type=port_type
    )
    loop.add_port(
        "flux_control_right", hw + 40, 0, 0, gf.rect(metal, 2.0), port_type=port_type
    )
    loop.add_port(
        "readout", 0, hh + 10, 90, gf.rect(metal, wire_width), port_type=port_type
    )
    loop.add_pin("flux_control_left", ["flux_control_left"])
    loop.add_pin("flux_control_right", ["flux_control_right"])
    loop.add_pin("readout", ["readout"])
    return loop


def flux_qubit_asymmetric(
    loop_width: float = 60.0,
    loop_height: float = 40.0,
    junction_width: float = 0.15,
    junction_height: float = 0.3,
    alpha_junction_width: float = 0.12,
    alpha_junction_height: float = 0.25,
    wire_width: float = 2.0,
    asymmetry_angle: float = 15.0,
    layer_metal: gt.LayerSpec = (1, 0),
    layer_junction: gt.LayerSpec = (2, 0),
    layer_alpha_junction: gt.LayerSpec = (3, 0),
    port_type: str = "electrical",
    *,
    _flux_rect: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Creates an asymmetric flux qubit for reduced flux noise sensitivity.

    An asymmetric flux qubit has a loop geometry that is not perfectly symmetric,
    which can help reduce sensitivity to flux noise while maintaining controllability.

    Args:
        loop_width: Width of the superconducting loop in μm.
        loop_height: Height of the superconducting loop in μm.
        junction_width: Width of the beta Josephson junctions in μm.
        junction_height: Height of the beta Josephson junctions in μm.
        alpha_junction_width: Width of the alpha Josephson junction in μm.
        alpha_junction_height: Height of the alpha Josephson junction in μm.
        wire_width: Width of the superconducting wires in μm.
        asymmetry_angle: Angle of asymmetry in degrees.
        layer_metal: Layer for the metal wires.
        layer_junction: Layer for the beta Josephson junctions.
        layer_alpha_junction: Layer for the alpha Josephson junction.
        port_type: Type of port to add to the component.

    Returns:
        Component: A gdsfactory component with the asymmetric flux qubit geometry.

    Notes:
        An asymmetric flux qubit: a slanted superconducting loop with three
        Josephson junctions and two leads. gdsfactory9 flattens it; here
        `gdsfactory.boolean` builds the loop and its junction gaps directly.
    """
    import math

    metal, junction, alpha = (
        get_layer(layer_metal),
        get_layer(layer_junction),
        get_layer(layer_alpha_junction),
    )
    angle = math.radians(asymmetry_angle)
    hw, hh = loop_width / 2, loop_height / 2
    x_offset = loop_height * math.tan(angle)
    right_inset = wire_width / math.cos(angle)

    def right_edge(y: float) -> float:
        return hw + (y + hh) * math.tan(angle)

    def slanted_rectangle(
        center: tuple[float, float], width: float, height: float
    ) -> list[tuple[float, float]]:
        normal = (math.cos(angle), -math.sin(angle))
        tangent = (math.sin(angle), math.cos(angle))
        cx, cy = center
        return [
            (
                cx + sx * width / 2 * normal[0] + sy * height / 2 * tangent[0],
                cy + sx * width / 2 * normal[1] + sy * height / 2 * tangent[1],
            )
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]

    def flat(name: str, points: Sequence[tuple[float, float]]) -> gf.Component:
        component = gf.Component(name)
        component.add_polygon(points, metal)
        return component

    outer = flat("outer", [(-hw, -hh), (hw, -hh), (hw + x_offset, hh), (-hw, hh)])
    inner = flat(
        "inner",
        [
            (-hw + wire_width, -hh + wire_width),
            (right_edge(-hh + wire_width) - right_inset, -hh + wire_width),
            (right_edge(hh - wire_width) - right_inset, hh - wire_width),
            (-hw + wire_width, hh - wire_width),
        ],
    )
    loop = gf.boolean(outer, inner, layer1=metal, layer2=metal, layer=metal)
    margin = 0.05
    alpha_gap = gf.Component("alpha_gap")
    alpha_gap.add_rectangle(
        metal,
        -alpha_junction_width / 2 - margin,
        -hh - margin,
        alpha_junction_width / 2 + margin,
        -hh + wire_width + margin,
    )
    beta_gap_left = gf.Component("beta_gap_left")
    beta_gap_left.add_rectangle(
        metal,
        -hw - margin,
        -junction_height / 2 - margin,
        -hw + wire_width + margin,
        junction_height / 2 + margin,
    )
    normal = (math.cos(angle), -math.sin(angle))
    right_center = (
        right_edge(0.0) - wire_width / 2 * normal[0],
        -wire_width / 2 * normal[1],
    )
    beta_gap_right = flat(
        "beta_gap_right",
        slanted_rectangle(
            right_center, wire_width + 2 * margin, junction_height + 2 * margin
        ),
    )
    for gap in (alpha_gap, beta_gap_left, beta_gap_right):
        loop = gf.boolean(loop, gap, layer1=metal, layer2=metal, layer=metal)
    for junction_component in (
        _placed_rect(
            "alpha_junction",
            alpha,
            (
                -alpha_junction_width / 2,
                -hh + wire_width / 2 - alpha_junction_height / 2,
            ),
            (alpha_junction_width, alpha_junction_height),
            _flux_rect,
        ),
        _placed_rect(
            "beta_junction_left",
            junction,
            (-hw + wire_width / 2 - junction_width / 2, -junction_height / 2),
            (junction_width, junction_height),
            _flux_rect,
        ),
    ):
        loop << junction_component
    loop.add_polygon(
        slanted_rectangle(right_center, junction_width, junction_height), junction
    )
    loop.add_rectangle(metal, -wire_width / 2, hh, wire_width / 2, hh + 10)
    readout_y = loop_height / 4
    readout_start_x = right_edge(readout_y) - wire_width / 2
    loop.add_rectangle(
        metal,
        readout_start_x,
        readout_y - wire_width / 2,
        readout_start_x + 10 + wire_width / 2,
        readout_y + wire_width / 2,
    )
    loop.flatten()
    loop.add_port(
        "flux_control", 0, hh + 10, 90, gf.rect(metal, wire_width), port_type=port_type
    )
    loop.add_port(
        "readout",
        right_edge(readout_y) + 10,
        readout_y,
        0,
        gf.rect(metal, wire_width),
        port_type=port_type,
    )
    loop.add_pin("flux_control", ["flux_control"])
    loop.add_pin("readout", ["readout"])
    return loop
