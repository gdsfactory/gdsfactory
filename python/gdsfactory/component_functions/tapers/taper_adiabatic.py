"""tapers.taper_adiabatic: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Callable

import numpy as np

import gdsfactory as gf
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.tapers._helpers import core, profile

__all__ = ["neff_TE1550SOI_220nm", "taper_adiabatic"]

_NEFF_TE1550SOI_220NM = np.array(
    [
        1.02478963e-09,
        -8.65556534e-08,
        3.32415694e-06,
        -7.68408985e-05,
        1.19282177e-03,
        -1.31366332e-02,
        1.05721429e-01,
        -6.31057637e-01,
        2.80689677e00,
        -9.26867694e00,
        2.24535191e01,
        -3.90664800e01,
        4.71899278e01,
        -3.74726005e01,
        1.77381560e01,
        -1.12666286e00,
    ]
)


def neff_TE1550SOI_220nm(w: float) -> float | np.ndarray:
    """Returns the effective index of the fundamental TE mode for a 220nm-thick core with 3.45 index, fully clad with 1.44 index.

    Args:
        w: width in um.

    Returns:
        effective index.

    Notes:
        The effective index of the fundamental TE mode of a 220 nm core at
        1550 nm: gdsfactory9's compact polynomial model. Scalars and arrays.
    """
    return np.polyval(_NEFF_TE1550SOI_220NM, w)


def taper_adiabatic(
    width1: float = 0.5,
    width2: float = 5.0,
    length: float = 0,
    neff_w: Callable[..., float | np.ndarray] | None = None,
    alpha: float = 1,
    wavelength: float = 1.55,
    npoints: int = 200,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    max_length: float = 200,
) -> gf.Component:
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
        max_length: limit on the optimal length before rescaling. A shorter limit raises ValueError.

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
    cross_section = gf.get_cross_section(cross_section)
    neff_w = neff_w or neff_TE1550SOI_220nm
    layer, _ = core(cross_section)
    x_opt, w_opt = geometry.transition_adiabatic(
        width1,
        width2,
        neff_w,
        wavelength=wavelength,
        alpha=alpha,
        max_length=max_length,
    )
    length = length or float(x_opt[-1])
    if length <= 0 or npoints < 2:
        raise ValueError(
            "an adiabatic taper needs positive length and at least two points"
        )
    # Stretch the complete profile along x, preserving both end widths.
    x_array = np.linspace(0, length, npoints)
    y_array = np.interp(np.linspace(0, x_opt[-1], npoints), x_opt, w_opt) / 2
    c = gf.Component("taper_adiabatic")
    points = [(float(a), float(b)) for a, b in zip(x_array, y_array)]
    points += [(float(a), float(-b)) for a, b in zip(x_array, y_array)][::-1]
    c.add_polygon(points, layer)
    c.add_port("o1", 0, 0, 180, profile(cross_section, width1, layer))
    c.add_port("o2", length, 0, 0, profile(cross_section, width2, layer))
    return c
