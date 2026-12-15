import gdsfactory as gf
import numpy as np
from gdsfactory.component_functions._geometry import transition_sweep
from gdsfactory.component_functions.xsections import rib2, strip_rib_tip
import gdsfactory.component_functions as cf


@gf.cell(symbol="taper")
def taper_cross_section(
    cross_section1: gf.cross_section.CrossSectionSpec = "strip_rib_tip",
    cross_section2: gf.cross_section.CrossSectionSpec = "rib2",
    length=10.0,
    npoints=100,
    linear=False,
    width_type="sine",
    exclude_layers=None,
):
    r"""Returns taper transition between cross_section1 and cross_section2.

    Args:
        cross_section1: start cross_section factory.
        cross_section2: end cross_section factory.
        length: transition length.
        npoints: number of points.
        linear: shape of the transition, sine when False.
        width_type: shape of the transition ONLY IF linear is False
        exclude_layers: layers to exclude from the transition. Sections on these layers will be omitted from the component.

    ```text
                           _____________________
                          /
                  _______/______________________
                        /
       cross_section1  |        cross_section2
                  ______\_______________________
                         \
                          \_____________________
    ```

    Notes:
        A transition from `cross_section1` to `cross_section2` over `length`:
        each band's width and centre change by `width_type` (`sine`, `linear` or
        `parabolic`; `linear` True forces linear). `exclude_layers` omits those
        bands from the transition. The same profile at both ends is a straight.
    """
    return cf.taper_cross_section(
        cross_section1=cross_section1,
        cross_section2=cross_section2,
        length=length,
        npoints=npoints,
        linear=linear,
        width_type=width_type,
        exclude_layers=exclude_layers,
    )


@gf.cell(symbol="taper")
def taper_cross_section_linear(
    cross_section1: gf.cross_section.CrossSectionSpec = "strip_rib_tip",
    cross_section2: gf.cross_section.CrossSectionSpec = "rib2",
    length=10.0,
    npoints=2,
):
    r"""A `taper_cross_section` that changes linearly, sampled at its ends.

    Args:
        cross_section1: start cross_section factory.
        cross_section2: end cross_section factory.
        length: transition length.
        npoints: number of points.

    ```text
                           _____________________
                          /
                  _______/______________________
                        /
       cross_section1  |        cross_section2
                  ______\_______________________
                         \
                          \_____________________
    ```
    """
    return cf.taper_cross_section_linear(
        cross_section1=cross_section1,
        cross_section2=cross_section2,
        length=length,
        npoints=npoints,
        taper_cross_section="taper_cross_section",
    )


@gf.cell(symbol="taper")
def taper_cross_section_sine(
    cross_section1: gf.cross_section.CrossSectionSpec = "strip_rib_tip",
    cross_section2: gf.cross_section.CrossSectionSpec = "rib2",
    length=10.0,
    npoints=101,
):
    r"""A `taper_cross_section` that changes as a half cosine.

    Args:
        cross_section1: start cross_section factory.
        cross_section2: end cross_section factory.
        length: transition length.
        npoints: number of points.

    ```text
                           _____________________
                          /
                  _______/______________________
                        /
       cross_section1  |        cross_section2
                  ______\_______________________
                         \
                          \_____________________
    ```
    """
    return cf.taper_cross_section_sine(
        cross_section1=cross_section1,
        cross_section2=cross_section2,
        length=length,
        npoints=npoints,
        taper_cross_section="taper_cross_section",
    )


@gf.cell(symbol="taper")
def taper_cross_section_parabolic(
    cross_section1: gf.cross_section.CrossSectionSpec = "strip_rib_tip",
    cross_section2: gf.cross_section.CrossSectionSpec = "rib2",
    length=10.0,
    npoints=101,
):
    r"""A `taper_cross_section` that changes as a square root.

    Args:
        cross_section1: start cross_section factory.
        cross_section2: end cross_section factory.
        length: transition length.
        npoints: number of points.

    ```text
                           _____________________
                          /
                  _______/______________________
                        /
       cross_section1  |        cross_section2
                  ______\_______________________
                         \
                          \_____________________
    ```
    """
    return cf.taper_cross_section_parabolic(
        cross_section1=cross_section1,
        cross_section2=cross_section2,
        length=length,
        npoints=npoints,
        taper_cross_section="taper_cross_section",
    )
