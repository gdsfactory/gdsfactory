"""The demo's cross-section presets: wrappers over the SDK's.

The geometry lives once, in `gdsfactory.component_functions.xsections`. The demo keeps
its **own decorated factories** so its names stay `demo.xsections.*` and the
project scan finds them: the scan is a static walk over the project's own source,
so a re-export would hide them from it, and a host's cross-section picker — fed
from the scan — would list nothing.


"""

import gdsfactory as gf

import gdsfactory.component_functions.xsections as _impl


@gf.xsection
def strip(
    width=0.5,
    layer="WG",
    radius_min=3.5,
):
    """A single-layer waveguide core, `width` wide."""
    return _impl.strip(
        width=width,
        layer=layer,
        radius_min=radius_min,
    )


@gf.xsection
def rib(
    width=0.5,
    layer="WG",
    layer_slab="SLAB90",
    slab_offset=3.0,
    radius_min=7.0,
):
    """A rib waveguide: the core over a slab `slab_offset` wider on each side."""
    return _impl.rib(
        width=width,
        layer=layer,
        layer_slab=layer_slab,
        slab_offset=slab_offset,
        radius_min=radius_min,
    )


@gf.xsection
def metal_routing(
    width=10.0,
    layer="M3",
):
    """A metal wire (gdsfactory's `metal3`, its `metal_routing`)."""
    return _impl.metal_routing(
        width=width,
        layer=layer,
    )


@gf.xsection
def heater_metal(
    width=2.5,
    layer="HEATER",
):
    """A heater wire."""
    return _impl.heater_metal(
        width=width,
        layer=layer,
    )


@gf.xsection
def strip_heater_metal(
    width=0.5,
    heater_width=2.5,
    layer="WG",
    layer_heater="HEATER",
):
    """A strip waveguide with a heater drawn over it."""
    return _impl.strip_heater_metal(
        width=width,
        heater_width=heater_width,
        layer=layer,
        layer_heater=layer_heater,
    )


@gf.xsection
def cpw(
    width=10.0,
    gap=6.0,
    layer_metal="WG",
    layer_gap="SLAB150",
):
    """A coplanar waveguide: a `width` centre conductor with a `gap` on"""
    return _impl.cpw(
        width=width,
        gap=gap,
        layer_metal=layer_metal,
        layer_gap=layer_gap,
    )


@gf.xsection
def gs(
    trace_width=140.0,
    layer="M3",
    gap=120.0,
    layer_port="M3_ABSTRACT",
):
    """A ground-signal pair of `trace_width` metal lines `gap` apart, over a"""
    return _impl.gs(
        trace_width=trace_width,
        layer=layer,
        gap=gap,
        layer_port=layer_port,
    )


@gf.xsection
def gsg(
    trace_width=140.0,
    layer="M3",
    gap=100.0,
):
    """A ground-signal-ground line: a `trace_width` signal between two"""
    return _impl.gsg(
        trace_width=trace_width,
        layer=layer,
        gap=gap,
    )


@gf.xsection
def strip_rib_tip(
    width=0.5,
    width_tip=0.2,
    layer="WG",
    layer_slab="SLAB90",
    radius_min=5.0,
):
    """A strip with a `width_tip` slab under it: a rib's tip, where a taper"""
    return _impl.strip_rib_tip(
        width=width,
        width_tip=width_tip,
        layer=layer,
        layer_slab=layer_slab,
        radius_min=radius_min,
    )


@gf.xsection
def rib2(
    width=0.5,
    layer="WG",
    layer_slab="SLAB90",
    width_slab=6.0,
    radius_min=0,
):
    """A rib on a `width_slab` slab (gdsfactory's `rib2`: the slab's width"""
    return _impl.rib2(
        width=width,
        layer=layer,
        layer_slab=layer_slab,
        width_slab=width_slab,
        radius_min=radius_min,
    )


@gf.xsection
def strip_heater_metal_undercut(
    width=0.5,
    heater_width=2.5,
    trench_width=6.5,
    trench_gap=2.0,
    layer="WG",
    layer_heater="HEATER",
    layer_trench="DEEPTRENCH",
):
    """A strip waveguide with a metal heater and an undercut trench each side."""
    return _impl.strip_heater_metal_undercut(
        width=width,
        heater_width=heater_width,
        trench_width=trench_width,
        trench_gap=trench_gap,
        layer=layer,
        layer_heater=layer_heater,
        layer_trench=layer_trench,
    )


@gf.xsection
def strip_heater_doped(
    width=0.5,
    heater_width=2.0,
    heater_gap=0.8,
):
    """A strip waveguide with N++ doped heaters on both sides."""
    return _impl.strip_heater_doped(
        width=width,
        heater_width=heater_width,
        heater_gap=heater_gap,
    )


@gf.xsection
def rib_heater_doped(
    width=0.5,
    heater_width=2.0,
    heater_gap=0.8,
    slab_gap=0.2,
):
    """A rib waveguide with N++ doped heaters on both sides."""
    return _impl.rib_heater_doped(
        width=width,
        heater_width=heater_width,
        heater_gap=heater_gap,
        slab_gap=slab_gap,
    )


@gf.xsection
def npp(
    width=0.5,
    layer="NPP",
    radius_min=0,
):
    """An N++ doped band (gdsfactory's PDK `npp`), an electrical contact"""
    return _impl.npp(
        width=width,
        layer=layer,
        radius_min=radius_min,
    )


@gf.xsection
def pin(
    width=0.5,
    layer="WG",
    layer_slab="SLAB90",
    layer_p="PPP",
    layer_n="NPP",
    via_stack_width=9.0,
    via_stack_gap=0.55,
    slab_gap=-0.2,
    radius_min=3.5,
):
    """A rib PIN modulator profile (gdsfactory's `pin`): a `width` ridge on a"""
    return _impl.pin(
        width=width,
        layer=layer,
        layer_slab=layer_slab,
        layer_p=layer_p,
        layer_n=layer_n,
        via_stack_width=via_stack_width,
        via_stack_gap=via_stack_gap,
        slab_gap=slab_gap,
        radius_min=radius_min,
    )


@gf.xsection
def pn(
    width=0.5,
    layer="WG",
    layer_slab="SLAB90",
    gap_low_doping=0.0,
    gap_medium_doping=0.5,
    gap_high_doping=1.0,
    offset_low_doping=0.0,
    width_doping=8.0,
    width_slab=7.0,
    layer_p="P",
    layer_pp="PP",
    layer_ppp="PPP",
    layer_n="N",
    layer_np="NP",
    layer_npp="NPP",
    radius_min=0,
):
    """A rib PN junction profile (gdsfactory's `pn`): a `width` ridge over a"""
    return _impl.pn(
        width=width,
        layer=layer,
        layer_slab=layer_slab,
        gap_low_doping=gap_low_doping,
        gap_medium_doping=gap_medium_doping,
        gap_high_doping=gap_high_doping,
        offset_low_doping=offset_low_doping,
        width_doping=width_doping,
        width_slab=width_slab,
        layer_p=layer_p,
        layer_pp=layer_pp,
        layer_ppp=layer_ppp,
        layer_n=layer_n,
        layer_np=layer_np,
        layer_npp=layer_npp,
        radius_min=radius_min,
    )


@gf.xsection
def pn_with_contacts(
    width=0.5,
    layer="WG",
    layer_slab="SLAB90",
    gap_low_doping=0.0,
    gap_medium_doping=0.5,
    gap_high_doping=1.0,
    offset_low_doping=0.0,
    width_doping=2.425,
    width_slab=4.85,
    layer_via="VIAC",
    width_via=0.5,
    layer_metal="M1",
    radius_min=0,
):
    """A `pn` ridge with a via and a metal contact band outside the doping on"""
    return _impl.pn_with_contacts(
        width=width,
        layer=layer,
        layer_slab=layer_slab,
        gap_low_doping=gap_low_doping,
        gap_medium_doping=gap_medium_doping,
        gap_high_doping=gap_high_doping,
        offset_low_doping=offset_low_doping,
        width_doping=width_doping,
        width_slab=width_slab,
        layer_via=layer_via,
        width_via=width_via,
        layer_metal=layer_metal,
        radius_min=radius_min,
    )


@gf.xsection
def pn_ge_detector_si_contacts(
    width_si=6.0,
    layer_si="WG",
    width_ge=3.0,
    layer_ge="GE",
    gap_low_doping=0.6,
    gap_medium_doping=0.9,
    gap_high_doping=1.1,
    width_doping=8.0,
    layer_p="P",
    layer_pp="PP",
    layer_ppp="PPP",
    layer_n="N",
    layer_np="NP",
    layer_npp="NPP",
    radius_min=0,
):
    """A Ge photodetector profile (gdsfactory's `pn_ge_detector_si_contacts`):"""
    return _impl.pn_ge_detector_si_contacts(
        width_si=width_si,
        layer_si=layer_si,
        width_ge=width_ge,
        layer_ge=layer_ge,
        gap_low_doping=gap_low_doping,
        gap_medium_doping=gap_medium_doping,
        gap_high_doping=gap_high_doping,
        width_doping=width_doping,
        layer_p=layer_p,
        layer_pp=layer_pp,
        layer_ppp=layer_ppp,
        layer_n=layer_n,
        layer_np=layer_np,
        layer_npp=layer_npp,
        radius_min=radius_min,
    )
