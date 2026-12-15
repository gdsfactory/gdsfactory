import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions.grating_couplers.functions import _polygon, _tooth
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.tapers.taper import taper
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.grating_couplers.grating_coupler_elliptical_trenches import (
    _trenches,
)


@gf.cell(symbol="grating-coupler")
def grating_coupler_elliptical_trenches(
    polarization="te",
    taper_length=16.6,
    taper_angle=30.0,
    trenches_extra_angle=9.0,
    wavelength=1.53,
    fiber_angle=15.0,
    grating_line_width=0.343,
    neff=2.638,
    ncladding=1.443,
    layer_trench="SHALLOW_ETCH",
    p_start=26,
    n_periods=30,
    end_straight_length=0.2,
    taper="taper",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Returns Grating coupler with defined trenches.

    Some foundries define the grating coupler by a shallow etch step (trenches)
    Others define the slab that they keep (see grating_coupler_elliptical)

    Args:
        polarization: 'te' or 'tm'.
        taper_length: taper length from straight I/O.
        taper_angle: grating flare angle.
        trenches_extra_angle: extra angle for the trenches.
        wavelength: grating transmission central wavelength.
        fiber_angle: fibre polish angle in degrees.
        grating_line_width: of the 220 ridge.
        neff: tooth effective index.
        ncladding: cladding index.
        layer_trench: for the trench.
        p_start: first tooth.
        n_periods: number of grating teeth.
        end_straight_length: at the end of straight.
        taper: taper function.
        cross_section: cross_section spec.

                      fiber

    ```text
                   /  /  /  /
                  /  /  /  /
                _|-|_|-|_|-|___
        WG  o1  ______________|
    ```

    Notes:
        An elliptical grating etched as trenches: `n_periods` elliptical
        trenches on `layer_trench` over a wide `taper` fanning out at
        `taper_angle`. `taper` is the taper component that fans the grating into
        the waveguide.
    """
    return cf.grating_coupler_elliptical_trenches(
        polarization=polarization,
        taper_length=taper_length,
        taper_angle=taper_angle,
        trenches_extra_angle=trenches_extra_angle,
        wavelength=wavelength,
        fiber_angle=fiber_angle,
        grating_line_width=grating_line_width,
        neff=neff,
        ncladding=ncladding,
        layer_trench=layer_trench,
        p_start=p_start,
        n_periods=n_periods,
        end_straight_length=end_straight_length,
        taper=taper,
        cross_section=cross_section,
    )


@gf.cell(symbol="grating-coupler")
def grating_coupler_te(
    polarization="te",
    taper_length=16.6,
    taper_angle=35.0,
    trenches_extra_angle=9.0,
    wavelength=1.53,
    fiber_angle=15.0,
    grating_line_width=0.343,
    neff=2.638,
    ncladding=1.443,
    layer_trench="SHALLOW_ETCH",
    p_start=26,
    n_periods=30,
    end_straight_length=0.2,
    taper="taper",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """`grating_coupler_elliptical_trenches` for TE, fanning out at 35
    degrees.

    Args:
        polarization: 'te' or 'tm'.
        taper_length: taper length from straight I/O.
        taper_angle: grating flare angle.
        trenches_extra_angle: extra angle for the trenches.
        wavelength: grating transmission central wavelength.
        fiber_angle: fibre polish angle in degrees.
        grating_line_width: of the 220 ridge.
        neff: tooth effective index.
        ncladding: cladding index.
        layer_trench: for the trench.
        p_start: first tooth.
        n_periods: number of grating teeth.
        end_straight_length: at the end of straight.
        taper: taper function.
        cross_section: cross_section spec.

                      fiber

    ```text
                   /  /  /  /
                  /  /  /  /
                _|-|_|-|_|-|___
        WG  o1  ______________|
    ```
    """
    return cf.grating_coupler_te(
        polarization=polarization,
        taper_length=taper_length,
        taper_angle=taper_angle,
        trenches_extra_angle=trenches_extra_angle,
        wavelength=wavelength,
        fiber_angle=fiber_angle,
        grating_line_width=grating_line_width,
        neff=neff,
        ncladding=ncladding,
        layer_trench=layer_trench,
        p_start=p_start,
        n_periods=n_periods,
        end_straight_length=end_straight_length,
        taper=taper,
        cross_section=cross_section,
    )


@gf.cell(symbol="grating-coupler")
def grating_coupler_tm(
    polarization="tm",
    taper_length=16.6,
    taper_angle=30.0,
    trenches_extra_angle=9.0,
    wavelength=1.53,
    fiber_angle=15.0,
    grating_line_width=0.6,
    neff=1.8,
    ncladding=1.443,
    layer_trench="SHALLOW_ETCH",
    p_start=26,
    n_periods=30,
    end_straight_length=0.2,
    taper="taper",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """`grating_coupler_elliptical_trenches` for TM: wider lines and a lower
    effective index.

    Args:
        polarization: 'te' or 'tm'.
        taper_length: taper length from straight I/O.
        taper_angle: grating flare angle.
        trenches_extra_angle: extra angle for the trenches.
        wavelength: grating transmission central wavelength.
        fiber_angle: fibre polish angle in degrees.
        grating_line_width: of the 220 ridge.
        neff: tooth effective index.
        ncladding: cladding index.
        layer_trench: for the trench.
        p_start: first tooth.
        n_periods: number of grating teeth.
        end_straight_length: at the end of straight.
        taper: taper function.
        cross_section: cross_section spec.

                      fiber

    ```text
                   /  /  /  /
                  /  /  /  /
                _|-|_|-|_|-|___
        WG  o1  ______________|
    ```
    """
    return cf.grating_coupler_tm(
        polarization=polarization,
        taper_length=taper_length,
        taper_angle=taper_angle,
        trenches_extra_angle=trenches_extra_angle,
        wavelength=wavelength,
        fiber_angle=fiber_angle,
        grating_line_width=grating_line_width,
        neff=neff,
        ncladding=ncladding,
        layer_trench=layer_trench,
        p_start=p_start,
        n_periods=n_periods,
        end_straight_length=end_straight_length,
        taper=taper,
        cross_section=cross_section,
    )
