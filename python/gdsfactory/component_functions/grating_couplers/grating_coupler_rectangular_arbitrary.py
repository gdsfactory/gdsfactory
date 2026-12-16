"""grating_couplers.grating_coupler_rectangular_arbitrary: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["grating_coupler_rectangular_arbitrary"]


def grating_coupler_rectangular_arbitrary(
    gaps: tuple[float, ...] = (0.2,) * 10,
    widths: tuple[float, ...] = (0.5,) * 10,
    width_grating: float = 11.0,
    length_taper: float = 150.0,
    polarization: str = "te",
    wavelength: float = 1.55,
    layer_grating: gt.LayerSpec | None = None,
    layer_slab: gt.LayerSpec | None = None,
    slab_xmin: float = -1.0,
    slab_offset: float = 1.0,
    fiber_angle: float = 15,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
    r"""Grating coupler uniform with rectangular shape (not elliptical).

    Therefore it needs a longer taper.
    Grating teeth are straight instead of elliptical.

    Args:
        gaps: list of gaps between grating teeth.
        widths: list of grating widths.
        width_grating: grating teeth width.
        length_taper: taper length (um).
        polarization: 'te' or 'tm'.
        wavelength: in um.
        layer_grating: Optional layer for grating. \ by default None uses cross_section.layer. \ if different from cross_section.layer expands taper.
        layer_slab: layer that protects the slab under the grating.
        slab_xmin: where 0 is at the start of the taper.
        slab_offset: from edge of grating to edge of the slab.
        fiber_angle: in degrees.
        cross_section: for input waveguide port.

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
        A grating coupler with an arbitrary list of tooth `gaps` and `widths`:
        a taper to `width_grating` then one straight tooth per pair, on
        `layer_grating` (the cross-section core by default), over a slab
        `slab_offset` larger on each side (none when `layer_slab` is empty). `o1`
        is the waveguide; `o2`, the fibre port, sits midway along the grating.
        `polarization`, `wavelength` and `fiber_angle` are recorded as info.
        `slab_xmin` is accepted for compatibility but, as in gdsfactory9, the slab
        starts at `length_taper - slab_offset` when `layer_slab` is given.
    """
    cross_section = gf.get_cross_section(cross_section)
    layer, wg_width = core(cross_section)
    layer = layer_grating or layer
    c = gf.Component("grating_coupler_rectangular_arbitrary")
    taper_ref = c << gf.get_cell(taper)(
        length=length_taper,
        width1=wg_width,
        width2=width_grating,
        cross_section=cross_section,
    )
    c.add_port("o1", port=taper_ref["o1"])
    xi = length_taper
    y0 = width_grating / 2
    for width, gap in zip(widths, gaps):
        xi += gap
        c.add_polygon([(xi, -y0), (xi, y0), (xi + width, y0), (xi + width, -y0)], layer)
        xi += width
    if layer_slab:
        slab_xmin = length_taper - slab_offset
        slab_xmax = length_taper + sum(widths) + sum(gaps) + slab_offset
        yslab = (width_grating + 2 * slab_offset) / 2
        c.add_polygon(
            [
                (slab_xmin, yslab),
                (slab_xmax, yslab),
                (slab_xmax, -yslab),
                (slab_xmin, -yslab),
            ],
            get_layer(layer_slab),
        )
    c.info["polarization"] = polarization
    c.info["wavelength"] = wavelength
    c.info["fiber_angle"] = fiber_angle
    c.add_port(
        "o2",
        round((xi + length_taper) / 2, 3),
        0,
        0,
        gf.rect(layer, width_grating),
        port_type=f"vertical_{polarization}",
    )
    return c
