import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["ring_double_pn", "ring_single_pn"]


@gf.cell(symbol="ring-arc")
def _ring_arc(
    radius: float = 5.0,
    angle: float = -250.0,
    cross_section: gf.cross_section.CrossSectionSpec = "pn_with_contacts",
    slab_simplify: float = 0.0,
) -> gf.Component:
    """One arc of a pn ring, swept: ports `o1`/`o2` on the core, a port on each
    contact band (a band outside the profile's core), and the slab simplified
    by `slab_simplify` (0 leaves it exact)."""
    return cf._ring_arc(
        radius=radius,
        angle=angle,
        cross_section=cross_section,
        slab_simplify=slab_simplify,
    )


@gf.cell(symbol="ring-pn-contacts")
def _pn_ring(
    radius: float = 5.0,
    doping_angle: float = 250.0,
    pn_vias_width: float = 3.0,
    slab_simplify: float = 0.05,
    pn_cross_section: str = "pn_with_contacts",
    pn_vias: str = "via_stack_slab_m3",
    cross_section: gf.cross_section.CrossSectionSpec = "rib",
) -> gf.Component:
    """The ring of `ring_single_pn`: a `pn_cross_section` arc joined to a
    `cross_section` arc (its slab simplified) around the origin, a `pn_vias`
    stack on each contact. Ports `sig`/`gnd` are those stacks' north ports."""
    return cf._pn_ring(
        radius=radius,
        doping_angle=doping_angle,
        pn_vias_width=pn_vias_width,
        slab_simplify=slab_simplify,
        pn_cross_section=pn_cross_section,
        pn_vias=pn_vias,
        cross_section=cross_section,
        _ring_arc="_ring_arc",
    )


@gf.cell(symbol="ring-pn-core")
def _pn_ring_double(
    radius: float = 5.0,
    doping_angle: float = 85.0,
    cross_section: gf.cross_section.CrossSectionSpec = "rib",
    pn_cross_section: str = "pn_with_contacts",
) -> gf.Component:
    """The ring of `ring_double_pn`: two doped `pn_cross_section` arcs and two
    undoped `cross_section` arcs (gdsfactory9 extrudes both from the arguments
    of `ring_double_pn`), the doped ones joining the undoped ones around the
    circle."""
    return cf._pn_ring_double(
        radius=radius,
        doping_angle=doping_angle,
        cross_section=cross_section,
        pn_cross_section=pn_cross_section,
        _ring_arc="_ring_arc",
    )


@gf.cell(symbol="ring-double-pn")
def ring_double_pn(
    add_gap: float = 0.3,
    drop_gap: float = 0.3,
    radius: float = 5.0,
    doping_angle: float = 85,
    cross_section: gf.cross_section.CrossSectionSpec = "rib",
    pn_cross_section: str = "pn_with_contacts",
    doped_heater: bool = True,
    doped_heater_angle_buffer: float = 10,
    doped_heater_layer: gt.LayerSpec = "NPP",
    doped_heater_width: float = 0.5,
    doped_heater_waveguide_offset: float = 2.175,
    heater_vias: gt.ComponentSpecOrComponent = "via_stack_heater_ring_pn",
    with_drop: bool = True,
    pn_vias: gt.ComponentSpecOrComponent | None = "via_stack_slab_m3",
    pn_vias_width: float = 3.0,
) -> gf.Component:
    """Returns add-drop pn ring with optional doped heater.

    Args:
        add_gap: gap to add waveguide. Bottom gap.
        drop_gap: gap to drop waveguide. Top gap.
        radius: for the bend and coupler.
        doping_angle: angle in degrees representing portion of ring that is doped.
        cross_section: cross_section spec for non-PN doped rib waveguide sections.
        pn_cross_section: cross section of pn junction.
        doped_heater: boolean for if we include doped heater or not.
        doped_heater_angle_buffer: angle in degrees buffering heater from pn junction.
        doped_heater_layer: doping layer for heater.
        doped_heater_width: width of doped heater.
        doped_heater_waveguide_offset: distance from the center of the ring waveguide to the center of the doped heater.
        heater_vias: components specifications for heater vias
        with_drop: boolean for if we include drop waveguide or not.
        pn_vias: junction via stack with a north-facing e2 port. None omits the stacks.
        pn_vias_width: side length of the square junction via stacks in um.

    Notes:
        An add-drop pn ring with an optional doped heater: a `_pn_ring_double`
        between an add and a drop waveguide, with a heater arc above and below.
        Ports `o1`/`o2` (add), `o3`/`o4` (drop) and `htr_*` on the heater.
        The M1 tracks on each doped arc carry `sig_left` and `gnd_left` or
        `sig_right` and `gnd_right`. The stacks sit midway along the tracks
        to keep the junction contacts clear of the heater contacts.
    """
    return cf.ring_double_pn(
        add_gap=add_gap,
        drop_gap=drop_gap,
        radius=radius,
        doping_angle=doping_angle,
        cross_section=cross_section,
        pn_cross_section=pn_cross_section,
        doped_heater=doped_heater,
        doped_heater_angle_buffer=doped_heater_angle_buffer,
        doped_heater_layer=doped_heater_layer,
        doped_heater_width=doped_heater_width,
        doped_heater_waveguide_offset=doped_heater_waveguide_offset,
        heater_vias=heater_vias,
        with_drop=with_drop,
        pn_vias=pn_vias,
        pn_vias_width=pn_vias_width,
        straight="straight",
        _pn_ring_double="_pn_ring_double",
        _ring_arc="_ring_arc",
    )


@gf.cell(symbol="ring-single-pn")
def ring_single_pn(
    gap: float = 0.3,
    radius: float = 5.0,
    doping_angle: float = 250.0,
    cross_section: gf.cross_section.CrossSectionSpec = "rib",
    pn_cross_section: gf.cross_section.CrossSectionSpec = "pn_with_contacts",
    doped_heater: bool = True,
    doped_heater_angle_buffer: float = 10.0,
    doped_heater_layer: gt.LayerSpec = "NPP",
    doped_heater_width: float = 0.5,
    doped_heater_waveguide_offset: float = 1.175,
    heater_vias: gt.ComponentSpecOrComponent = "via_stack_heater_ring_pn",
    pn_vias: gt.ComponentSpecOrComponent = "via_stack_slab_m3",
    pn_vias_width: float = 3.0,
) -> gf.Component:
    """Returns single pn ring with optional doped heater.

    Args:
        gap: gap between for coupler.
        radius: for the bend and coupler.
        doping_angle: angle in degrees representing portion of ring that is doped.
        cross_section: cross_section spec for non-PN doped rib waveguide sections.
        pn_cross_section: cross section of pn junction.
        doped_heater: boolean for if we include doped heater or not.
        doped_heater_angle_buffer: angle in degrees buffering heater from pn junction.
        doped_heater_layer: doping layer for heater.
        doped_heater_width: width of doped heater.
        doped_heater_waveguide_offset: distance from the center of the ring waveguide to the center of the doped heater.
        heater_vias: components specifications for heater vias.
        pn_vias: components specifications for pn vias.
        pn_vias_width: width of pn vias.

    Notes:
        A single pn ring (gdsfactory9's `ring_single_pn`): the bus is ports
        `o1`/`o2`, the contacts `sig`/`gnd`, and the optional doped heater
        `heater_sig`/`heater_gnd`.

        A known divergence: gdsfactory9 simplifies the undoped slab with shapely,
        which the demo cannot reproduce to the last bit, so it draws the slab
        simplified by 0.05 um (`_pn_ring`'s `slab_simplify`) and the cell is
        accepted as `diverges`.
    """
    return cf.ring_single_pn(
        gap=gap,
        radius=radius,
        doping_angle=doping_angle,
        cross_section=cross_section,
        pn_cross_section=pn_cross_section,
        doped_heater=doped_heater,
        doped_heater_angle_buffer=doped_heater_angle_buffer,
        doped_heater_layer=doped_heater_layer,
        doped_heater_width=doped_heater_width,
        doped_heater_waveguide_offset=doped_heater_waveguide_offset,
        heater_vias=heater_vias,
        pn_vias=pn_vias,
        pn_vias_width=pn_vias_width,
        straight="straight",
        _pn_ring="_pn_ring",
        _ring_arc="_ring_arc",
    )
