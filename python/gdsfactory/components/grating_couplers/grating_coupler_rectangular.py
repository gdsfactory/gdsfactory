import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.tapers.taper import taper
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="grating-coupler")
def grating_coupler_rectangular(
    n_periods=20,
    period=0.75,
    fill_factor=0.5,
    width_grating=11.0,
    length_taper=150.0,
    polarization="te",
    wavelength=1.55,
    taper="taper",
    layer_slab="SLAB150",
    layer_grating=None,
    fiber_angle=15,
    slab_xmin=-1.0,
    slab_offset=1.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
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
    return cf.grating_coupler_rectangular(
        n_periods=n_periods,
        period=period,
        fill_factor=fill_factor,
        width_grating=width_grating,
        length_taper=length_taper,
        polarization=polarization,
        wavelength=wavelength,
        taper=taper,
        layer_slab=layer_slab,
        layer_grating=layer_grating,
        fiber_angle=fiber_angle,
        slab_xmin=slab_xmin,
        slab_offset=slab_offset,
        cross_section=cross_section,
    )
