"""grating_couplers.grating_coupler_elliptical: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.grating_couplers.functions import (
    _polygon,
    _snap,
    _taper_points,
    _tooth,
)
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core

__all__ = [
    "grating_coupler_elliptical",
    "grating_coupler_elliptical_te",
    "grating_coupler_elliptical_tm",
]


def _elliptical(
    name: str,
    polarization: str,
    taper_length: float,
    taper_angle: float,
    wavelength: float,
    fiber_angle: float,
    grating_line_width: float,
    neff: float,
    nclad: float,
    n_periods: int,
    big_last_tooth: bool,
    layer_slab: gt.LayerSpec,
    slab_xmin: float,
    slab_offset: float,
    spiked: bool,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    layer, wg_width = core(cross_section)
    sthc = np.sin(fiber_angle * np.pi / 180)
    d = neff**2 - nclad**2 * sthc**2
    a1 = float(round(wavelength * neff / d, 3))
    b1 = float(round(wavelength / np.sqrt(d), 3))
    x1 = float(round(wavelength * nclad * sthc / d, 3))
    period = a1 + x1
    c = gf.Component(name)
    p = taper_length / period
    x_output = a1 * p + x1 * p - taper_length
    _polygon(
        c, layer, _taper_points(a1 * p, b1 * p, x_output, x1 * p, taper_angle, wg_width)
    )
    width = float(_snap(grating_line_width))
    gap = float(_snap(period - grating_line_width))
    xi = taper_length
    for _ in range(n_periods):
        xi += gap + width / 2
        p = xi / period
        _polygon(
            c, layer, _tooth(p * a1, p * b1, p * x1, width, taper_angle, spiked=spiked)
        )
        xi += width / 2
    w = 1.0
    total_length = (
        period * n_periods
        + taper_length
        + grating_line_width / 2
        + period
        - grating_line_width
        + w / 2
    )
    if big_last_tooth:
        a = total_length / (1 + x1 / a1)
        _polygon(
            c, layer, _tooth(a, b1 / a1 * a, x1 / a1 * a, w, taper_angle, spiked=False)
        )
    x = float(np.round(taper_length + x_output, 3))
    c.add_port("o1", x_output, 0, 180, cross_section)
    if layer_slab:
        xmin = slab_xmin + x_output + taper_length
        half = (c.ysize + 2 * slab_offset) / 2
        c.add_rectangle(
            get_layer(layer_slab), xmin, -half, total_length + slab_offset, half
        )
    c.add_port(
        "o2", x, 0, 0, gf.rect(layer, 10.0), port_type=f"vertical_{polarization}"
    )
    return c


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
        `wavelength`, over a slab. `o1` is the waveguide, `o2` the fibre port,
        of type `vertical_<polarization>`.
    """
    cross_section = gf.get_cross_section(cross_section)
    return _elliptical(
        "grating_coupler_elliptical",
        polarization,
        taper_length,
        taper_angle,
        wavelength,
        fiber_angle,
        grating_line_width,
        neff,
        nclad,
        n_periods,
        big_last_tooth,
        layer_slab,
        slab_xmin,
        slab_offset,
        spiked,
        cross_section,
    )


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
    cross_section = gf.get_cross_section(cross_section)
    return _elliptical(
        "grating_coupler_elliptical_te",
        polarization,
        taper_length,
        taper_angle,
        wavelength,
        fiber_angle,
        grating_line_width,
        neff,
        nclad,
        n_periods,
        big_last_tooth,
        layer_slab,
        slab_xmin,
        slab_offset,
        spiked,
        cross_section,
    )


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
    cross_section = gf.get_cross_section(cross_section)
    return _elliptical(
        "grating_coupler_elliptical_tm",
        polarization,
        taper_length,
        taper_angle,
        wavelength,
        fiber_angle,
        grating_line_width,
        neff,
        nclad,
        n_periods,
        big_last_tooth,
        layer_slab,
        slab_xmin,
        slab_offset,
        spiked,
        cross_section,
    )
