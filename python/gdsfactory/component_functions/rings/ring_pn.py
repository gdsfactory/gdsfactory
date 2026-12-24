"""rings.ring_pn: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.couplers._helpers import snap2
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["ring_double_pn", "ring_single_pn"]


def _contact_ports(cross_section: gf.CrossSection) -> dict[int, tuple[str, str]]:
    """The `extra_ports` for a profile's M1 contact bands, `e1_`/`e2_` named by
    the side their band sits on (gdsfactory9's `ring_single_pn` naming)."""
    ports = {}
    for index, (layer, low, high) in enumerate(cross_section.bands()):
        if layer == get_layer("M1"):
            side = "top" if low + high > 0 else "bot"
            ports[index] = (f"e1_{side}", f"e2_{side}")
    return ports


def _ring_arc(
    radius: float = 5.0,
    angle: float = -250.0,
    cross_section: gf.cross_section.CrossSectionSpec = "pn_with_contacts",
    slab_simplify: float = 0.0,
) -> gf.Component:
    """One arc of a pn ring, swept: ports `o1`/`o2` on the core, a port on each
    contact band (a band outside the profile's core), and the slab simplified
    by `slab_simplify` (0 leaves it exact)."""
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("_ring_arc")
    simplify = (
        {
            index: slab_simplify
            for index, (layer, _, _) in enumerate(cross_section.bands())
            if index not in cross_section.core_bands and layer == get_layer("SLAB90")
        }
        if slab_simplify
        else None
    )
    geometry.sweep(
        c,
        geometry.arc(radius, angle),
        cross_section,
        0.0,
        angle,
        ports=("o1", "o2"),
        extra_ports=_contact_ports(cross_section),
        simplify=simplify,
    )
    return c


def _pn_ring(
    radius: float = 5.0,
    doping_angle: float = 250.0,
    pn_vias_width: float = 3.0,
    slab_simplify: float = 0.05,
    pn_cross_section: str = "pn_with_contacts",
    pn_vias: str = "via_stack_slab_m3",
    cross_section: gf.cross_section.CrossSectionSpec = "rib",
    *,
    _ring_arc: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """The ring of `ring_single_pn`: a `pn_cross_section` arc joined to a
    `cross_section` arc (its slab simplified) around the origin, a `pn_vias`
    stack on each contact. Ports `sig`/`gnd` are those stacks' north ports."""
    pn_profile = gf.get_cross_section(pn_cross_section)
    undoping_angle = 360 - doping_angle
    r = gf.Component("_pn_ring")
    doped = r << gf.get_cell(_ring_arc)(
        radius=radius, angle=-doping_angle, cross_section=pn_profile
    )
    undoped = r << gf.get_cell(_ring_arc)(
        radius=radius,
        angle=undoping_angle,
        cross_section=gf.get_cross_section(cross_section),
        slab_simplify=slab_simplify,
    )
    # The arc starts at the origin, below its own centre.
    undoped.move((0, -radius)).rotate(-undoping_angle / 2)
    doped.connect("o1", undoped["o1"])
    via = gf.get_cell(pn_vias)(size=(pn_vias_width, pn_vias_width))
    gnd = r << via
    gnd.x = doped["e1_top"].x
    gnd.y = doped["e1_top"].y
    sig = r << via
    sig.x = doped["e2_bot"].x
    sig.y = doped["e2_bot"].y
    r.add_port("sig", port=sig["e2"])
    r.add_port("gnd", port=gnd["e2"])
    return r


def _pn_ring_double(
    radius: float = 5.0,
    doping_angle: float = 85.0,
    cross_section: gf.cross_section.CrossSectionSpec = "rib",
    pn_cross_section: str = "pn_with_contacts",
    *,
    _ring_arc: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """The ring of `ring_double_pn`: two doped `pn_cross_section` arcs and two
    undoped `cross_section` arcs (gdsfactory9 extrudes both from the arguments
    of `ring_double_pn`), the doped ones joining the undoped ones around the
    circle."""
    cross_section = gf.get_cross_section(cross_section)
    pn_profile = gf.get_cross_section(pn_cross_section)
    undoping_angle = 180 - doping_angle
    r = gf.Component("_pn_ring_double")
    left = r << gf.get_cell(_ring_arc)(
        radius=radius, angle=-doping_angle, cross_section=pn_profile
    )
    right = r << gf.get_cell(_ring_arc)(
        radius=radius, angle=-doping_angle, cross_section=pn_profile
    )
    bottom = r << gf.get_cell(_ring_arc)(
        radius=radius, angle=undoping_angle, cross_section=cross_section
    )
    top = r << gf.get_cell(_ring_arc)(
        radius=radius, angle=undoping_angle, cross_section=cross_section
    )
    bottom.rotate(-undoping_angle / 2)
    bottom.x = 0
    left.connect("o1", bottom["o1"])
    right.connect("o2", bottom["o2"])
    top.connect("o2", left["o2"])
    return r


def _add_pn_contacts(
    c: gf.Component,
    ring: gf.Instance,
    radius: float,
    profile: gf.CrossSection,
    pn_vias: gt.ComponentSpecOrComponent,
    width: float,
    heaters: list[gf.Instance],
) -> None:
    """Contact the two M1 tracks of each clockwise doped arc."""
    contacts = _contact_ports(profile)
    if not contacts:
        return
    m1 = get_layer("M1")
    tracks = ring.to_component().extract([m1])
    # At large doping angles the heater can already touch the end of a
    # track. Checking the new stacks alone would miss this short on M1.
    if any(gf.select(h, tracks, "interacting", layer1=m1).layers for h in heaters):
        raise ValueError("A heater contact touches a PN track on M1")
    via = gf.get_component(pn_vias, size=(width, width))
    bands = profile.bands()
    occupied = list(heaters)
    for index, (start, _) in contacts.items():
        _, low, high = bands[index]
        # The e1_top track is inside the ring, e2_bot outside. A 3 um
        # square centred on e1_top covers a heater terminal at radius 5.
        # At each arc's midpoint the normal is horizontal, so the signed
        # band offset gives the landing radius directly.
        track = radius - (low + high) / 2
        terminal = "gnd" if start == "e1_top" else "sig"
        near = track - via.xsize / 2
        far = math.hypot(track + via.xsize / 2, via.ysize / 2)
        if near <= radius + profile.width / 2 and far >= radius - profile.width / 2:
            raise ValueError("PN via footprint overlaps the ring waveguide")
        for side, sign in (("left", -1), ("right", 1)):
            name = f"{terminal}_{side}"
            ref = c << via
            ref.center = (sign * track, 0)
            if any(
                ref.xmin <= other.xmax
                and ref.xmax >= other.xmin
                and ref.ymin <= other.ymax
                and ref.ymax >= other.ymin
                for other in occupied
            ):
                raise ValueError(f"PN via {name} overlaps another contact")
            occupied.append(ref)
            landing = gf.select(tracks, ref, "overlapping", layer1=m1)
            if len(landing.polygons(m1)) != 1:
                raise ValueError(f"PN via {name} must land on exactly one M1 track")
            c.add_port(name, port=ref["e2"])
            c.add_pin(name, [name])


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
    *,
    straight: gt.ComponentSpecOrComponent,
    _pn_ring_double: gt.ComponentSpecOrComponent,
    _ring_arc: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    pn_profile = gf.get_cross_section(pn_cross_section)
    add_gap = snap2(add_gap)
    drop_gap = snap2(drop_gap)
    undoping_angle = 180 - doping_angle
    _, pn_width = core(pn_profile)
    c = gf.Component("ring_double_pn")
    length = 2 * radius * math.sin(math.radians(undoping_angle / 2))

    th = c << gf.get_cell(straight)(length=length, cross_section=cross_section)
    th.x = 0
    th.y = -radius - add_gap - th["o1"].width / 2 - pn_width / 2

    ring = c << gf.get_cell(_pn_ring_double)(
        radius=radius,
        doping_angle=doping_angle,
        cross_section=cross_section,
        pn_cross_section=pn_profile,
    )
    ring.center = (0, 0)

    drop_waveguide_dy = radius + drop_gap + th["o1"].width / 2 + pn_width / 2

    heaters = []
    if doped_heater:
        heater_radius = radius - doped_heater_waveguide_offset
        heater_angle = undoping_angle - doped_heater_angle_buffer
        heater = gf.get_cell(_ring_arc)(
            radius=heater_radius,
            angle=heater_angle,
            cross_section=gf.rect(get_layer(doped_heater_layer), 0.5),
        )
        via = gf.get_component(heater_vias)

        bottom_heater = c << heater
        bottom_heater.rotate(-heater_angle / 2)
        bottom_heater.x = th.x
        bottom_heater.y = th.y + (
            doped_heater_waveguide_offset + doped_heater_width / 2 + add_gap
        )
        bl = c << via
        br = c << via
        bl.x, bl.y = bottom_heater["o1"].x, bottom_heater["o1"].y
        br.x, br.y = bottom_heater["o2"].x, bottom_heater["o2"].y

        top_heater = c << heater
        top_heater.rotate(180 - heater_angle / 2)
        top_heater.x = th.x
        top_heater.y = drop_waveguide_dy - (
            doped_heater_waveguide_offset + doped_heater_width / 2 + drop_gap
        )
        tl = c << via
        tr = c << via
        tl.x, tl.y = top_heater["o1"].x, top_heater["o1"].y
        tr.x, tr.y = top_heater["o2"].x, top_heater["o2"].y

        c.add_port("htr_top_sig", port=tl["e2"])
        c.add_port("htr_top_gnd", port=tr["e2"])
        c.add_port("htr_bot_sig", port=bl["e2"])
        c.add_port("htr_bot_gnd", port=br["e2"])
        c.add_pin("htr_top_sig", ["htr_top_sig"])
        c.add_pin("htr_top_gnd", ["htr_top_gnd"])
        c.add_pin("htr_bot_sig", ["htr_bot_sig"])
        c.add_pin("htr_bot_gnd", ["htr_bot_gnd"])
        heaters = [bl, br, tl, tr]

    c.add_port("o1", port=th["o1"])
    c.add_port("o2", port=th["o2"])

    if with_drop:
        drop = c << gf.get_cell(straight)(length=length, cross_section=cross_section)
        drop.x = 0
        drop.y = drop_waveguide_dy
        c.add_port("o3", port=drop["o2"])
        c.add_port("o4", port=drop["o1"])
    if pn_vias is not None:
        _add_pn_contacts(c, ring, radius, pn_profile, pn_vias, pn_vias_width, heaters)
    c.flatten()
    return c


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
    *,
    straight: gt.ComponentSpecOrComponent,
    _pn_ring: gt.ComponentSpecOrComponent,
    _ring_arc: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    pn_profile = gf.get_cross_section(pn_cross_section)
    gap = snap2(gap)
    undoping_angle = 360 - doping_angle
    _, bus_width = core(cross_section)
    _, pn_width = core(pn_profile)
    c = gf.Component("ring_single_pn")
    bus = c << gf.get_cell(straight)(
        length=2 * radius * math.sin(math.radians(undoping_angle / 2)),
        cross_section=cross_section,
    )
    bus.x = 0
    bus.y = -radius - gap - bus_width / 2 - pn_width / 2 + 0.576
    ring = c << gf.get_cell(_pn_ring)(
        radius=radius,
        doping_angle=doping_angle,
        pn_vias_width=pn_vias_width,
        pn_cross_section=pn_profile,
        pn_vias=pn_vias,
        cross_section=cross_section,
    )
    # The undoped arc, of the width of the bus, faces it.
    ring.movey(bus.y + bus_width + gap + radius)
    if doped_heater:
        heater_radius = radius - doped_heater_waveguide_offset
        heater_angle = undoping_angle - doped_heater_angle_buffer
        heater = c << gf.get_cell(_ring_arc)(
            radius=heater_radius,
            angle=heater_angle,
            cross_section=gf.rect(get_layer(doped_heater_layer), 0.5),
        )
        heater.rotate(-heater_angle / 2)
        heater.x = bus.x
        heater.y = (
            bus.y
            + doped_heater_waveguide_offset
            + doped_heater_width / 2
            + gap
            + radius / 4
        )
        heater_vias = gf.get_cell(heater_vias)()
        bl = c << heater_vias
        bl.xmin = heater["o1"].x
        bl.ymax = heater["o1"].y
        br = c << heater_vias
        br.xmax = heater["o2"].x
        br.ymax = heater["o2"].y
        c.add_port("heater_sig", port=bl["e4"])
        c.add_port("heater_gnd", port=br["e4"])
        c.add_pin("heater_sig", ["heater_sig"])
        c.add_pin("heater_gnd", ["heater_gnd"])
    c.add_port("o1", port=bus["o1"])
    c.add_port("o2", port=bus["o2"])
    c.add_ports(ring.ports)
    c.add_pin("sig", ["sig"])
    c.add_pin("gnd", ["gnd"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
