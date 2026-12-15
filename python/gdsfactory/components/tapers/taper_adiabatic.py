import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.tapers._helpers import core, profile
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.tapers.taper_adiabatic import (
    _NEFF_TE1550SOI_220NM,
    neff_TE1550SOI_220nm,
)


@gf.cell(symbol="taper")
def taper_adiabatic(
    width1=0.5,
    width2=5.0,
    length=0,
    neff_w=None,
    alpha=1,
    wavelength=1.55,
    npoints=200,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    max_length=200,
):
    """Returns a straight adiabatic_taper from an effective index callable.

    Args:
        width1: initial width.
        width2: final width.
        length: 0 uses the optimized length, and otherwise the optimal shape is compressed/stretched to the specified length.
        neff_w: a callable that returns the effective index as a function of width - By default, will use a compact model of neff(y) for fundamental 1550 nm TE mode of 220nm-thick core with 3.45 index, fully clad with 1.44 index. Many coefficients are needed to capture the behaviour.
        alpha: parameter that scales the rate of width change. - closer to 0 means longer and more adiabatic; - 1 is the intuitive limit beyond which higher order modes are excited; - [2] reports good performance up to 1.4 for fundamental TE in SOI (for multiple core thicknesses)
        wavelength: wavelength in um.
        npoints: number of points for sampling.
        cross_section: cross_section specification.
        max_length: maximum length for the taper.

    References:
        [1] Burns, W. K., et al. "Optical waveguide parabolic coupling horns." Appl. Phys. Lett., vol. 30, no. 1, 1 Jan. 1977, pp. 28-30, doi:10.1063/1.89199.
        [2] Fu, Yunfei, et al. "Efficient adiabatic silicon-on-insulator waveguide taper." Photonics Res., vol. 2, no. 3, 1 June 2014, pp. A41-A44, doi:10.1364/PRJ.2.000A41.
        npoints: number of points for sampling

    Notes:
        An adiabatic taper from `width1` to `width2` following the optimal
        curve of the built-in effective-index model `neff_TE1550SOI_220nm`.
        `length` 0 uses the curve's own length; otherwise the shape is stretched
        to it.
    """
    return cf.taper_adiabatic(
        width1=width1,
        width2=width2,
        length=length,
        neff_w=neff_w,
        alpha=alpha,
        wavelength=wavelength,
        npoints=npoints,
        cross_section=cross_section,
        max_length=max_length,
    )
