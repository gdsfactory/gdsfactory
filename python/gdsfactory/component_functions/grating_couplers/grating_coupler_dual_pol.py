"""grating_couplers.grating_coupler_dual_pol: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.tapers._helpers import core

__all__ = ["grating_coupler_dual_pol"]


def grating_coupler_dual_pol(
    unit_cell: gt.ComponentSpecOrComponent = "grating_coupler_dual_pol_unit_cell",
    period_x: float = 0.58,
    period_y: float = 0.58,
    x_span: float = 11.0,
    y_span: float = 11.0,
    length_taper: float = 150.0,
    width_taper: float = 10.0,
    polarization: str = "te",
    wavelength: float = 1.55,
    taper: gt.ComponentSpecOrComponent = "taper",
    base_layer: gt.LayerSpec = "WG",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    r"""2 dimensional, dual polarization grating coupler.

    Based on a photonic crystal with a unit cell that is usually an ellipse,
    a rectangle or a circle.
    The default values are loosely based on Taillaert et al,
    "A Compact Two-Dimensional Grating Coupler Used as a Polarization Splitter",
    IEEE Phot. Techn. Lett. 15(9), 2003.

    Args:
        unit_cell: component describing the unit cell of the photonic crystal.
        period_x: spacing between unit cells in the x direction [um].
        period_y: spacing between unit cells in the y direction [um].
        x_span: full x span of the photonic crystal.
        y_span: full y span of the photonic crystal.
        length_taper: taper length [um].
        width_taper: width of the taper at the grating coupler side [um].
        polarization: polarization of the grating coupler.
        wavelength: operation wavelength [um]
        taper: function to generate the tapers.
        base_layer: layer to draw over the whole photonic crystal (necessary if the unit cells are etched into a base layer).
        cross_section: for the routing waveguides.

        side view
                      fiber

                   /  /  /  /
                  /  /  /  /

    ```text
                _|-|_|-|_|-|___  --> unit_cells
                   base_layer |
            o1  ______________|
    ```


        top view

    ```text
                   -------------
               // | o   o   o  |
        o1 __ //  | o   o   o  |
              \\  | o   o   o  |
               \\ | o   o   o  |
                   -------------
                   \\         //
                    \\       //
                         |
                         o2
    ```

    Notes:
        A dual-polarization grating: a square of `grating_coupler_dual_pol_unit_cell`s
        on a base rectangle, fed by a `taper` from the west (`o1`) and from the
        south (`o2`); the fibre port is named `vertical_<polarization>`.
        gdsfactory9 places the cells as one array reference and takes the unit
        cell and taper as components; here they are separate references to the
        demo's.
    """
    cross_section = gf.get_cross_section(cross_section)
    layer, wg_width = core(cross_section)
    c = gf.Component("grating_coupler_dual_pol")
    c << gf.get_cell(rectangle)(size=(x_span, y_span), layer=base_layer, centered=True)
    num_x, num_y = int(np.floor(x_span / period_x)), int(np.floor(y_span / period_y))
    cell = gf.get_component(unit_cell)
    # The first cell's `xmin`/`ymin` sits at `-(num * period) / 2`. Place them
    # as one array reference as gdsfactory does: its micron origin and pitch
    # convert to database units once, rounding ties away from zero, where
    # `move`ing each cell would divide by an inexact `db_in_user` and round
    # every shifted copy separately.
    dx = -(num_x * period_x) / 2 - cell.xmin
    dy = -(num_y * period_y) / 2 - cell.ymin
    c.add_ref(
        cell,
        x=dx,
        y=dy,
        columns=num_x,
        rows=num_y,
        column_pitch=period_x,
        row_pitch=period_y,
    )
    vertical = f"vertical_{polarization.lower()}"
    c.add_port(vertical, 0, 0, 0, gf.rect(layer, x_span), port_type=vertical)
    c.info["wavelength"] = wavelength
    feed = gf.get_component(
        taper,
        length=length_taper,
        width1=wg_width,
        width2=width_taper,
        cross_section=cross_section,
    )
    west = c << feed
    west.xmax = -x_span / 2
    west.y = 0
    c.add_port("o1", port=west["o1"])
    south = c << feed
    south.rotate(90)
    south.x = 0
    south.ymax = -y_span / 2
    c.add_port("o2", port=south["o1"])
    return c
