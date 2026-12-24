"""grating_couplers.grating_coupler_elliptical_arbitrary: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.grating_couplers.functions import _arbitrary

__all__ = ["grating_coupler_elliptical_arbitrary", "grating_coupler_elliptical_uniform"]


def grating_coupler_elliptical_uniform(
    n_periods: int = 20,
    period: float = 0.75,
    fill_factor: float = 0.5,
    taper_length: float = 16.6,
    taper_angle: float = 60.0,
    wavelength: float = 1.554,
    fiber_angle: float = 15.0,
    nclad: float = 1.443,
    layer_slab: gt.LayerSpec = "SLAB150",
    layer_grating: gt.LayerSpec = "",
    taper_to_slab_offset: float = -3.0,
    spiked: bool = True,
    bias_gap: float = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Grating coupler with parametrization based on Lumerical FDTD simulation.

    The ellipticity is derived from Lumerical knowledge base
    it depends on fiber_angle (degrees), neff, and nclad

    Args:
        n_periods: number of grating periods.
        period: grating pitch in um.
        fill_factor: ratio of grating width vs gap.
        taper_length:
        taper_angle:
        wavelength:
        fiber_angle:
        nclad:
        layer_slab:
        layer_grating:
        taper_to_slab_offset:
        spiked:
        bias_gap:
        cross_section:

    Keyword Args:
        taper_length: taper length from input.
        taper_angle: grating flare angle.
        wavelength: grating transmission central wavelength (um).
        fiber_angle: fibre angle in degrees determines ellipticity.
        neff: tooth effective index to compute ellipticity.
        nclad: cladding effective index to compute ellipticity.
        layer_slab: Optional slab.
        taper_to_slab_offset: where 0 is at the start of the taper.
        polarization: te or tm.
        spiked: grating teeth have spikes to avoid drc errors..
        bias_gap: etch gap (um).
            Positive bias increases gap and reduces width to keep period constant.
        cross_section: cross_section spec for waveguide port.
        kwargs: cross_section settings.

                      fiber

                   /  /  /  /
                  /  /  /  /

    ```text
                _|-|_|-|_|-|___ layer
                   layer_slab |
            o1  ______________|
    ```

    Notes:
        gdsfactory9's `grating_coupler_elliptical_arbitrary` with `n_periods`
        equal teeth: each `period * fill_factor` wide with the rest of the
        period as the gap, every tooth on its own ellipse matched to its period.
        `layer_grating` empty means the waveguide's layer.
    """
    cross_section = gf.get_cross_section(cross_section)
    gaps = (period * (1 - fill_factor),) * n_periods
    widths = (period * fill_factor,) * n_periods
    return _arbitrary(
        "grating_coupler_elliptical_uniform",
        gaps,
        widths,
        taper_length,
        taper_angle,
        wavelength,
        fiber_angle,
        nclad,
        layer_slab,
        layer_grating,
        taper_to_slab_offset,
        spiked,
        bias_gap,
        cross_section,
    )


def grating_coupler_elliptical_arbitrary(
    gaps: tuple[float, ...] = (0.1,) * 10,
    widths: tuple[float, ...] = (0.5,) * 10,
    taper_length: float = 16.6,
    taper_angle: float = 60.0,
    wavelength: float = 1.554,
    fiber_angle: float = 15.0,
    nclad: float = 1.443,
    layer_slab: gt.LayerSpec = "SLAB150",
    layer_grating: gt.LayerSpec | None = None,
    taper_to_slab_offset: float = -3.0,
    polarization: str = "te",
    spiked: bool = True,
    bias_gap: float = 0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Grating coupler with parametrization based on Lumerical FDTD simulation.

    The ellipticity is derived from Lumerical knowledge base
    it depends on fiber_angle (degrees), neff, and nclad

    Args:
        gaps: list of gaps.
        widths: list of widths.
        taper_length: taper length from input.
        taper_angle: grating flare angle.
        wavelength: grating transmission central wavelength (um).
        fiber_angle: fibre angle in degrees determines ellipticity.
        nclad: cladding effective index to compute ellipticity.
        layer_slab: Optional slab.
        layer_grating: Optional layer for grating. by default None uses cross_section.layer. if different from cross_section.layer expands taper.
        taper_to_slab_offset: 0 is where taper ends.
        polarization: te or tm.
        spiked: grating teeth have spikes to avoid drc errors.
        bias_gap: etch gap (um). Positive bias increases gap and reduces width to keep period constant.
        cross_section: cross_section spec for waveguide port.

    Notes:
        Ellipse conventions, see <https://en.wikipedia.org/wiki/Ellipse>

        c = (a1 ** 2 - b1 ** 2) ** 0.5
        e = (1 - (b1 / a1) ** 2) ** 0.5

    ```text
                      fiber

                   /  /  /  /
                  /  /  /  /

                _|-|_|-|_|-|___ layer
                   layer_slab |
            o1  ______________|
    ```

    Notes:
        One elliptical tooth per `(gap, width)`, each on the ellipse matched to
        its period; gdsfactory9's defaults. gdsfactory9 takes the gaps and widths as
        sequences (here tuples). `bias_gap` widens every gap and narrows every tooth
        by it; `layer_grating` empty means the waveguide's layer. `polarization` and
        `wavelength` are recorded as info, as gdsfactory9 does.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = _arbitrary(
        "grating_coupler_elliptical_arbitrary",
        gaps,
        widths,
        taper_length,
        taper_angle,
        wavelength,
        fiber_angle,
        nclad,
        layer_slab,
        layer_grating,
        taper_to_slab_offset,
        spiked,
        bias_gap,
        cross_section,
        polarization,
    )
    c.info["polarization"] = polarization
    c.info["wavelength"] = wavelength
    return c
