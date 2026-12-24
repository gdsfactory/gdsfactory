"""grating_couplers.grating_coupler_elliptical_trenches: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.grating_couplers.functions import _polygon, _tooth
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core

__all__ = [
    "grating_coupler_elliptical_trenches",
    "grating_coupler_te",
    "grating_coupler_tm",
]


def _trenches(
    name: str,
    polarization: str,
    taper_length: float,
    taper_angle: float,
    trenches_extra_angle: float,
    wavelength: float,
    fiber_angle: float,
    grating_line_width: float,
    neff: float,
    ncladding: float,
    layer_trench: gt.LayerSpec,
    p_start: int,
    n_periods: int,
    end_straight_length: float,
    taper: gt.ComponentSpecOrComponent,
    cross_section: gf.cross_section.CrossSectionSpec,
) -> gf.Component:
    layer, wg_width = core(cross_section)
    sthc = np.sin(fiber_angle * np.pi / 180)
    d = neff**2 - ncladding**2 * sthc**2
    a1 = round(wavelength * neff / d, 3)
    b1 = round(wavelength / np.sqrt(d), 3)
    x1 = round(wavelength * ncladding * sthc / d, 3)
    period = float(a1 + x1)
    c = gf.Component(name)
    trench = get_layer(layer_trench)
    for p in range(p_start, p_start + n_periods + 1):
        _polygon(
            c,
            trench,
            _tooth(
                p * a1,
                p * b1,
                p * x1,
                period - grating_line_width,
                taper_angle + trenches_extra_angle,
            ),
        )
    p_taper = p_start - 1
    x_output = a1 * p_taper + x1 * p_taper - taper_length + grating_line_width / 2
    xmax = x_output + taper_length + n_periods * period + 3
    y = wg_width / 2 + np.tan(taper_angle / 2 * np.pi / 180) * xmax
    flare = c << gf.get_component(
        taper,
        width1=wg_width,
        width2=float(2 * y),
        length=float(xmax + end_straight_length - x_output),
        cross_section=cross_section,
    )
    flare.xmin = x_output
    c.add_port("o1", port=flare["o1"])
    c.add_port(
        "o2",
        float(np.round(taper_length + period * n_periods / 2, 3)),
        0,
        0,
        gf.rect(layer, 10.0),
        port_type=f"vertical_{polarization}",
    )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def grating_coupler_elliptical_trenches(
    polarization: str = "te",
    taper_length: float = 16.6,
    taper_angle: float = 30.0,
    trenches_extra_angle: float = 9.0,
    wavelength: float = 1.53,
    fiber_angle: float = 15.0,
    grating_line_width: float = 0.343,
    neff: float = 2.638,
    ncladding: float = 1.443,
    layer_trench: gt.LayerSpec = "SHALLOW_ETCH",
    p_start: int = 26,
    n_periods: int = 30,
    end_straight_length: float = 0.2,
    taper: gt.ComponentSpecOrComponent = "taper",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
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
    cross_section = gf.get_cross_section(cross_section)
    return _trenches(
        "grating_coupler_elliptical_trenches",
        polarization,
        taper_length,
        taper_angle,
        trenches_extra_angle,
        wavelength,
        fiber_angle,
        grating_line_width,
        neff,
        ncladding,
        layer_trench,
        p_start,
        n_periods,
        end_straight_length,
        taper,
        cross_section,
    )


def grating_coupler_te(
    polarization: str = "te",
    taper_length: float = 16.6,
    taper_angle: float = 35.0,
    trenches_extra_angle: float = 9.0,
    wavelength: float = 1.53,
    fiber_angle: float = 15.0,
    grating_line_width: float = 0.343,
    neff: float = 2.638,
    ncladding: float = 1.443,
    layer_trench: gt.LayerSpec = "SHALLOW_ETCH",
    p_start: int = 26,
    n_periods: int = 30,
    end_straight_length: float = 0.2,
    taper: gt.ComponentSpecOrComponent = "taper",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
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
    cross_section = gf.get_cross_section(cross_section)
    return _trenches(
        "grating_coupler_te",
        polarization,
        taper_length,
        taper_angle,
        trenches_extra_angle,
        wavelength,
        fiber_angle,
        grating_line_width,
        neff,
        ncladding,
        layer_trench,
        p_start,
        n_periods,
        end_straight_length,
        taper,
        cross_section,
    )


def grating_coupler_tm(
    polarization: str = "tm",
    taper_length: float = 16.6,
    taper_angle: float = 30.0,
    trenches_extra_angle: float = 9.0,
    wavelength: float = 1.53,
    fiber_angle: float = 15.0,
    grating_line_width: float = 0.6,
    neff: float = 1.8,
    ncladding: float = 1.443,
    layer_trench: gt.LayerSpec = "SHALLOW_ETCH",
    p_start: int = 26,
    n_periods: int = 30,
    end_straight_length: float = 0.2,
    taper: gt.ComponentSpecOrComponent = "taper",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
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
    cross_section = gf.get_cross_section(cross_section)
    return _trenches(
        "grating_coupler_tm",
        polarization,
        taper_length,
        taper_angle,
        trenches_extra_angle,
        wavelength,
        fiber_angle,
        grating_line_width,
        neff,
        ncladding,
        layer_trench,
        p_start,
        n_periods,
        end_straight_length,
        taper,
        cross_section,
    )
