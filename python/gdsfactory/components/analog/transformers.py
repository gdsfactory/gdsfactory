from collections.abc import Sequence
from typing import Any

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory._stub import stub

__all__ = [
    "get_extended_layer_stack",
    "stacked_transformer",
    "symmetric_transformer",
    "transformer_concentric_secondary",
    "via3",
]


@gf.cell
def transformer_concentric_secondary(
    width: float = 3.0,
    space: float = 3.1,
    diameter: float = 50.0,
    layer_metal: gt.LayerSpec = "M2",
    layer_jumper: gt.LayerSpec = "M1",
    via_size: float = 3.0,
    via: gt.ComponentSpecOrComponent = "via1",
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
    return cf.transformer_concentric_secondary(
        width=width,
        space=space,
        diameter=diameter,
        layer_metal=layer_metal,
        layer_jumper=layer_jumper,
        via_size=via_size,
        via=via,
        rectangle="rectangle",
    )


@gf.cell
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
    inductance: float = 3.3303e-11,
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
    return cf.symmetric_transformer(
        d_out=d_out,
        N1=N1,
        N2=N2,
        sides=sides,
        width=width,
        spacing=spacing,
        center_tap_primary=center_tap_primary,
        center_tap_secondary=center_tap_secondary,
        via_extent=via_extent,
        port_spacing=port_spacing,
        resistance=resistance,
        inductance=inductance,
        add_pgs=add_pgs,
        pgs_diameter=pgs_diameter,
        pgs_width=pgs_width,
        pgs_spacing=pgs_spacing,
        layer_winding=layer_winding,
        layer_underpass=layer_underpass,
        layers_pgs=layers_pgs,
        via=via,
    )


@gf.cell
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
    inductance: float = 3.3303e-11,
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
    return cf.stacked_transformer(
        d_out=d_out,
        N1=N1,
        N2=N2,
        sides=sides,
        width=width,
        spacing=spacing,
        center_tap_primary=center_tap_primary,
        center_tap_secondary=center_tap_secondary,
        via_extent=via_extent,
        port_spacing=port_spacing,
        via_primary=via_primary,
        via_secondary=via_secondary,
        resistance=resistance,
        inductance=inductance,
        add_pgs=add_pgs,
        pgs_diameter=pgs_diameter,
        pgs_width=pgs_width,
        pgs_spacing=pgs_spacing,
        layer_winding_primary=layer_winding_primary,
        layer_crossing_primary=layer_crossing_primary,
        layer_winding_secondary=layer_winding_secondary,
        layer_crossing_secondary=layer_crossing_secondary,
        layers_pgs=layers_pgs,
    )


@gf.cell
def via3(
    size: tuple[float, float] = (0.7, 0.7),
    enclosure: float = 1.0,
    pitch: float = 2.0,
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
    return cf.via3(size=size, enclosure=enclosure, pitch=pitch)


@stub(reason="needs: pdk")
def get_extended_layer_stack(*args: Any, **kwargs: Any) -> None:
    """gdsfactory9's ``get_extended_layer_stack``; gdsfactory10's generic PDK has no layer stack to extend."""
