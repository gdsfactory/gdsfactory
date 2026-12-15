"""Cross-sections the library's cells are drawn with.

The presets are `gdsfactory.cross_section`'s, re-exported: one factory per
name, so `"strip"` resolves to the same profile whichever module a project
imported first, and a library cell's ports carry the profile a user gets from
`gf.cross_section.strip()`. Each declares its domain.

`cpw` and `pn_with_contacts` are gdsfactory10's own (gdsfactory9 has no preset by
these names): the resonators' coplanar line and a `pn` with contact bands.

Each is a parametric factory; a cell takes the profile it is drawn
with as a parameter, `cross_section=strip()`, as gdsfactory9's cells take
`cross_section="strip"`.
"""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.cross_section import (
    gs,
    gsg,
    heater_metal,
    metal_routing,
    npp,
    pin,
    pn,
    pn_ge_detector_si_contacts,
    rib,
    rib2,
    rib_heater_doped,
    strip,
    strip_heater_doped,
    strip_heater_metal,
    strip_heater_metal_undercut,
    strip_rib_tip,
)
from gdsfactory.pdk import get_layer

__all__ = [
    "cpw",
    "gs",
    "gsg",
    "heater_metal",
    "metal_routing",
    "npp",
    "pin",
    "pn",
    "pn_ge_detector_si_contacts",
    "pn_with_contacts",
    "rib",
    "rib2",
    "rib_heater_doped",
    "strip",
    "strip_heater_doped",
    "strip_heater_metal",
    "strip_heater_metal_undercut",
    "strip_rib_tip",
]


@gf.xsection
def cpw(
    width: float = 10.0,
    gap: float = 6.0,
    layer_metal: gt.LayerSpec = "WG",
    layer_gap: gt.LayerSpec = "SLAB150",
) -> gf.CrossSection:
    """A coplanar waveguide: a `width` centre conductor with a `gap` on
    `layer_gap` along each side (gdsfactory9's resonators' `_cpw_cross_section`)."""
    gap_layer = get_layer(layer_gap)
    return gf.CrossSection(
        "cpw",
        [
            (get_layer(layer_metal), -width / 2, width / 2),
            (gap_layer, width / 2, width / 2 + gap),
            (gap_layer, -width / 2 - gap, -width / 2),
        ],
        radius_min=0,
        domain="electrical",
    )


@gf.xsection
def pn_with_contacts(
    width: float = 0.5,
    layer: gt.LayerSpec = "WG",
    layer_slab: gt.LayerSpec = "SLAB90",
    gap_low_doping: float = 0.0,
    gap_medium_doping: float = 0.5,
    gap_high_doping: float = 1.0,
    offset_low_doping: float = 0.0,
    width_doping: float = 2.425,
    width_slab: float = 4.85,
    layer_via: gt.LayerSpec = "VIAC",
    width_via: float = 0.5,
    layer_metal: gt.LayerSpec = "M1",
    radius_min: float = 0,
) -> gf.CrossSection:
    """A `pn` ridge with a via and a metal contact band outside the doping on
    each side (gdsfactory9's `cross_section_pn`), so an extrusion can put ports
    on the contacts."""
    base = pn(
        width=width,
        layer=layer,
        layer_slab=layer_slab,
        gap_low_doping=gap_low_doping,
        gap_medium_doping=gap_medium_doping,
        gap_high_doping=gap_high_doping,
        offset_low_doping=offset_low_doping,
        width_doping=width_doping,
        width_slab=width_slab,
        radius_min=radius_min,
    )
    offset = width_doping - width_via / 2
    bands = list(base.bands())
    for contact in (layer_via, layer_metal):
        bands.append(
            (get_layer(contact), offset - width_via / 2, offset + width_via / 2)
        )
        bands.append(
            (get_layer(contact), -offset - width_via / 2, -offset + width_via / 2)
        )
    return gf.CrossSection(
        "pn_with_contacts", bands, radius_min=radius_min, domain="optical"
    )
