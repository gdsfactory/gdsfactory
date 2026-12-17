import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["grating_coupler_dual_pol"]


@gf.cell(symbol="grating-dual-pol")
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
    return cf.grating_coupler_dual_pol(
        unit_cell=unit_cell,
        period_x=period_x,
        period_y=period_y,
        x_span=x_span,
        y_span=y_span,
        length_taper=length_taper,
        width_taper=width_taper,
        polarization=polarization,
        wavelength=wavelength,
        taper=taper,
        base_layer=base_layer,
        cross_section=cross_section,
        rectangle=gf.c.rectangle,
    )
