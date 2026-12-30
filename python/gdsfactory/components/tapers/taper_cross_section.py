from collections.abc import Sequence
from typing import Literal

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "taper_cross_section",
    "taper_cross_section_linear",
    "taper_cross_section_parabolic",
    "taper_cross_section_sine",
]


@gf.cell(symbol="taper")
def taper_cross_section(
    cross_section1: gf.cross_section.CrossSectionSpec = "strip_rib_tip",
    cross_section2: gf.cross_section.CrossSectionSpec = "rib2",
    length: float = 10.0,
    npoints: int = 100,
    linear: bool = False,
    width_type: str = "sine",
    exclude_layers: Sequence[gt.LayerSpec] | None = None,
    unpaired: Literal["drop", "tip", "error"] | None = None,
    tip_width: float | dict[str, float] | None = None,
) -> gf.Component:
    r"""Returns taper transition between cross_section1 and cross_section2.

    Args:
        cross_section1: start cross_section factory.
        cross_section2: end cross_section factory.
        length: transition length.
        npoints: number of points.
        linear: shape of the transition, sine when False.
        width_type: shape of the transition ONLY IF linear is False
        exclude_layers: layers to exclude from the transition. Sections on these layers will be omitted from the component.
        unpaired: what happens to a strip that has no partner on its layer in the
            other cross-section. "tip" tapers it to `tip_width` at the end it is
            missing from, around its own centre. "drop" leaves it out, "error"
            raises, and None leaves it out with a warning.
        tip_width: width of the tips in um, for every layer or by layer.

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
        `parabolic`; `linear` True forces linear). Cores pair in profile order.
        Auxiliary bands pair by layer and occurrence. Cores on two layers, as
        from silicon to nitride, count as unpaired. `exclude_layers` omits only
        auxiliary bands. The same profile at both ends is a straight. The
        warning about strips left out comes when the cell is built, not when it is
        read back from the store.
    """
    return cf.taper_cross_section(
        cross_section1=cross_section1,
        cross_section2=cross_section2,
        length=length,
        npoints=npoints,
        linear=linear,
        width_type=width_type,
        exclude_layers=exclude_layers,
        unpaired=unpaired,
        tip_width=tip_width,
    )


@gf.cell(symbol="taper")
def taper_cross_section_linear(
    cross_section1: gf.cross_section.CrossSectionSpec = "strip_rib_tip",
    cross_section2: gf.cross_section.CrossSectionSpec = "rib2",
    length: float = 10.0,
    npoints: int = 2,
) -> gf.Component:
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
    length: float = 10.0,
    npoints: int = 101,
) -> gf.Component:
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
    length: float = 10.0,
    npoints: int = 101,
) -> gf.Component:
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
