import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "grating_coupler_elliptical",
    "grating_coupler_elliptical_te",
    "grating_coupler_elliptical_tm",
]


@gf.cell(symbol="grating-coupler")
def grating_coupler_elliptical(
    polarization: str = "te",
    taper_length: float = 16.6,
    taper_angle: float = 40.0,
    wavelength: float = 1.554,
    fiber_angle: float = 15.0,
    grating_line_width: float = 0.343,
    neff: float = 2.638,
    nclad: float = 1.443,
    n_periods: int = 30,
    big_last_tooth: bool = False,
    layer_slab: gt.LayerSpec = "SLAB150",
    slab_xmin: float = -1.0,
    slab_offset: float = 2.0,
    spiked: bool = True,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Grating coupler with parametrization based on Lumerical FDTD simulation.

    Args:
        polarization: te or tm.
        taper_length: taper length from input.
        taper_angle: grating flare angle.
        wavelength: grating transmission central wavelength (um).
        fiber_angle: fibre angle in degrees determines ellipticity.
        grating_line_width: in um.
        neff: tooth effective index.
        nclad: cladding effective index.
        n_periods: number of periods.
        big_last_tooth: adds a big_last_tooth.
        layer_slab: layer that protects the slab under the grating.
        slab_xmin: where 0 is at the start of the taper.
        slab_offset: in um.
        spiked: grating teeth have sharp spikes to avoid non-manhattan drc errors.
        cross_section: specification (CrossSection, string or dict).

                      fiber

                   /  /  /  /
                  /  /  /  /

    ```text
                _|-|_|-|_|-|___ layer
                   layer_slab |
            o1  ______________|
    ```

    Notes:
        An elliptical grating coupler: a taper fanning out over `taper_angle`
        into `n_periods` confocal elliptical teeth matched to `fiber_angle` and
        `wavelength`, over a slab. `o1` is the waveguide, `o2` the fibre port
        (`polarization` names it in gdsfactory9).
    """
    return cf.grating_coupler_elliptical(
        polarization=polarization,
        taper_length=taper_length,
        taper_angle=taper_angle,
        wavelength=wavelength,
        fiber_angle=fiber_angle,
        grating_line_width=grating_line_width,
        neff=neff,
        nclad=nclad,
        n_periods=n_periods,
        big_last_tooth=big_last_tooth,
        layer_slab=layer_slab,
        slab_xmin=slab_xmin,
        slab_offset=slab_offset,
        spiked=spiked,
        cross_section=cross_section,
    )


@gf.cell(symbol="grating-coupler")
def grating_coupler_elliptical_te(
    polarization: str = "te",
    taper_length: float = 16.6,
    taper_angle: float = 40.0,
    wavelength: float = 1.554,
    fiber_angle: float = 15.0,
    grating_line_width: float = 0.343,
    neff: float = 2.638,
    nclad: float = 1.443,
    n_periods: int = 30,
    big_last_tooth: bool = False,
    layer_slab: gt.LayerSpec = "SLAB150",
    slab_xmin: float = -1.0,
    slab_offset: float = 2.0,
    spiked: bool = True,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """`grating_coupler_elliptical` for TE, its defaults (gdsfactory9's alias).

    Args:
        polarization: te or tm.
        taper_length: taper length from input.
        taper_angle: grating flare angle.
        wavelength: grating transmission central wavelength (um).
        fiber_angle: fibre angle in degrees determines ellipticity.
        grating_line_width: in um.
        neff: tooth effective index.
        nclad: cladding effective index.
        n_periods: number of periods.
        big_last_tooth: adds a big_last_tooth.
        layer_slab: layer that protects the slab under the grating.
        slab_xmin: where 0 is at the start of the taper.
        slab_offset: in um.
        spiked: grating teeth have sharp spikes to avoid non-manhattan drc errors.
        cross_section: specification (CrossSection, string or dict).

                      fiber

                   /  /  /  /
                  /  /  /  /

    ```text
                _|-|_|-|_|-|___ layer
                   layer_slab |
            o1  ______________|
    ```

    Notes:
        gdsfactory9 makes this name the same object as
        `grating_coupler_elliptical`. Here it is its own cell, so the
        factory scan and the name lookup still find it: it draws what
        `grating_coupler_elliptical` draws, under its own cell name.
    """
    return cf.grating_coupler_elliptical_te(
        polarization=polarization,
        taper_length=taper_length,
        taper_angle=taper_angle,
        wavelength=wavelength,
        fiber_angle=fiber_angle,
        grating_line_width=grating_line_width,
        neff=neff,
        nclad=nclad,
        n_periods=n_periods,
        big_last_tooth=big_last_tooth,
        layer_slab=layer_slab,
        slab_xmin=slab_xmin,
        slab_offset=slab_offset,
        spiked=spiked,
        cross_section=cross_section,
    )


@gf.cell(symbol="grating-coupler")
def grating_coupler_elliptical_tm(
    polarization: str = "tm",
    taper_length: float = 30.0,
    taper_angle: float = 40.0,
    wavelength: float = 1.554,
    fiber_angle: float = 15.0,
    grating_line_width: float = 0.707,
    neff: float = 1.8,
    nclad: float = 1.443,
    n_periods: int = 16,
    big_last_tooth: bool = False,
    layer_slab: gt.LayerSpec = "SLAB150",
    slab_xmin: float = -2.0,
    slab_offset: float = 2.0,
    spiked: bool = True,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """`grating_coupler_elliptical` for TM: wider teeth, a lower effective
    index and a longer taper.

    Args:
        polarization: te or tm.
        taper_length: taper length from input.
        taper_angle: grating flare angle.
        wavelength: grating transmission central wavelength (um).
        fiber_angle: fibre angle in degrees determines ellipticity.
        grating_line_width: in um.
        neff: tooth effective index.
        nclad: cladding effective index.
        n_periods: number of periods.
        big_last_tooth: adds a big_last_tooth.
        layer_slab: layer that protects the slab under the grating.
        slab_xmin: where 0 is at the start of the taper.
        slab_offset: in um.
        spiked: grating teeth have sharp spikes to avoid non-manhattan drc errors.
        cross_section: specification (CrossSection, string or dict).

                      fiber

                   /  /  /  /
                  /  /  /  /

    ```text
                _|-|_|-|_|-|___ layer
                   layer_slab |
            o1  ______________|
    ```
    """
    return cf.grating_coupler_elliptical_tm(
        polarization=polarization,
        taper_length=taper_length,
        taper_angle=taper_angle,
        wavelength=wavelength,
        fiber_angle=fiber_angle,
        grating_line_width=grating_line_width,
        neff=neff,
        nclad=nclad,
        n_periods=n_periods,
        big_last_tooth=big_last_tooth,
        layer_slab=layer_slab,
        slab_xmin=slab_xmin,
        slab_offset=slab_offset,
        spiked=spiked,
        cross_section=cross_section,
    )
