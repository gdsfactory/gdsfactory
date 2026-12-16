"""grating_couplers.grating_coupler_rectangular: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["grating_coupler_rectangular"]


def grating_coupler_rectangular(
    n_periods: int = 20,
    period: float = 0.75,
    fill_factor: float = 0.5,
    width_grating: float = 11.0,
    length_taper: float = 150.0,
    polarization: str = "te",
    wavelength: float = 1.55,
    taper: gt.ComponentSpecOrComponent = "taper",
    layer_slab: gt.LayerSpec = "SLAB150",
    layer_grating: gt.LayerSpec | None = None,
    fiber_angle: float = 15,
    slab_xmin: float = -1.0,
    slab_offset: float = 1.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""Grating coupler with rectangular shapes (not elliptical).

    Needs longer taper than elliptical.
    Grating teeth are straight.
    For a focusing grating take a look at grating_coupler_elliptical.

    Args:
        n_periods: number of grating teeth.
        period: grating pitch.
        fill_factor: ratio of grating width vs gap.
        width_grating: 11.
        length_taper: 150.
        polarization: 'te' or 'tm'.
        wavelength: in um.
        taper: function.
        layer_slab: layer that protects the slab under the grating.
        layer_grating: layer for the grating.
        fiber_angle: in degrees.
        slab_xmin: where 0 is at the start of the taper.
        slab_offset: from edge of grating to edge of the slab.
        cross_section: for input waveguide port.

        side view
                      fiber

                   /  /  /  /
                  /  /  /  /

    ```text
                _|-|_|-|_|-|___ layer
                   layer_slab |
            o1  ______________|
    ```


    ```text
        top view     _________
                    /| | | | |
                   / | | | | |
                  /taper_angle
                 /_ _| | | | |
        wg_width |   | | | | |
                 \   | | | | |
                  \  | | | | |
                   \ | | | | |
                    \|_|_|_|_|
                 <-->
                taper_length
    ```

    Notes:
        A straight grating: a `taper` from the waveguide to `width_grating`,
        then `n_periods` teeth of `period * fill_factor` on `layer_grating` (the
        core layer by default), over a slab `slab_offset` larger on each side (none
        when `layer_slab` is empty). `o1` is the waveguide; `o2`, the fibre port,
        sits midway along the grating. `polarization`, `wavelength` and
        `fiber_angle` are recorded as info. `slab_xmin` is accepted for
        compatibility but, as in gdsfactory9, the slab starts at `length_taper -
        slab_offset` when `layer_slab` is given.
    """
    cross_section = gf.get_cross_section(cross_section)
    layer, wg_width = core(cross_section)
    layer = layer_grating or layer
    c = gf.Component("grating_coupler_rectangular")
    tapered = c << gf.get_component(
        taper,
        length=length_taper,
        width1=wg_width,
        width2=width_grating,
        cross_section=cross_section,
    )
    tooth_width = gf.snap.snap_to_grid(period * fill_factor)
    last_x = 0.0
    for i in range(n_periods):
        xmin = gf.snap.snap_to_grid(length_taper + i * period)
        last_x = xmin + tooth_width / 2
        c.add_rectangle(
            layer, xmin, -width_grating / 2, xmin + tooth_width, width_grating / 2
        )
    c.info["polarization"] = polarization
    c.info["wavelength"] = wavelength
    c.info["fiber_angle"] = fiber_angle
    if layer_slab:
        slab_xmin = length_taper - slab_offset
        half = width_grating / 2 + slab_offset
        c.add_rectangle(
            get_layer(layer_slab),
            slab_xmin,
            -half,
            length_taper + n_periods * period + slab_offset,
            half,
        )
    c.add_port("o1", port=tapered["o1"], cross_section=cross_section)
    c.add_port(
        "o2",
        round((length_taper + last_x) / 2, 3),
        0,
        0,
        gf.rect(layer, width_grating),
        port_type=f"vertical_{polarization}",
    )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
