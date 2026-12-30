"""tapers.taper_cross_section: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence
from typing import Literal

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import transition_sweep

__all__ = [
    "taper_cross_section",
    "taper_cross_section_linear",
    "taper_cross_section_parabolic",
    "taper_cross_section_sine",
]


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
        auxiliary bands. The same profile at both ends is a straight.
    """
    cross_section1 = gf.get_cross_section(cross_section1)
    cross_section2 = gf.get_cross_section(cross_section2)
    from gdsfactory.component_functions.tapers._helpers import _resolve

    cross_section1 = _resolve(cross_section1)
    cross_section2 = _resolve(cross_section2)
    if exclude_layers:
        from gdsfactory.pdk import get_layer_tuple

        excluded = {get_layer_tuple(layer) for layer in exclude_layers}

        def _filter(xs: gf.CrossSection) -> gf.CrossSection:
            cores = set(xs.core_bands)
            kept = [
                index
                for index, band in enumerate(xs.bands())
                if index in cores or band[0] not in excluded
            ]
            bands = [xs.bands()[index] for index in kept]
            tolerances = dict(xs.simplify)
            simplify = [
                (at, tolerances[index])
                for at, index in enumerate(kept)
                if index in tolerances
            ]
            return gf.CrossSection(
                xs.name,
                bands,
                [at for at, index in enumerate(kept) if index in cores],
                xs.radius_min,
                domain=xs.domain,
                simplify=simplify or None,
            )

        cross_section1 = _filter(cross_section1)
        cross_section2 = _filter(cross_section2)
    # "The same profile at both ends is a straight": a named pair compares by
    # reference, an anonymous pair by value (two anonymous profiles are not the
    # same just because neither has a factory reference).
    same = (
        cross_section1.reference == cross_section2.reference
        and cross_section1.reference is not None
    ) or cross_section1 == cross_section2
    if same:
        c = gf.Component("taper_cross_section")
        gf.extrude(c, cross_section1, [(0, 0), (length, 0)])
        return c
    kind = "linear" if linear else width_type
    c = gf.Component("taper_cross_section")
    points = [(x, 0.0) for x in np.linspace(0, length, npoints).tolist()]
    transition_sweep(
        c,
        points,
        cross_section1,
        cross_section2,
        kind,
        kind,
        0,
        0,
        unpaired=unpaired,
        tip_width=tip_width,
    )
    return c


def taper_cross_section_linear(
    cross_section1: gf.cross_section.CrossSectionSpec = "strip_rib_tip",
    cross_section2: gf.cross_section.CrossSectionSpec = "rib2",
    length: float = 10.0,
    npoints: int = 2,
    *,
    taper_cross_section: gt.ComponentSpecOrComponent,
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
    cross_section1 = gf.get_cross_section(cross_section1)
    cross_section2 = gf.get_cross_section(cross_section2)
    c = gf.Component("taper_cross_section_linear")
    taper = gf.get_cell(taper_cross_section)(
        cross_section1=cross_section1,
        cross_section2=cross_section2,
        length=length,
        npoints=npoints,
        linear=True,
    )
    c.add_ports((c << taper).ports)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def taper_cross_section_sine(
    cross_section1: gf.cross_section.CrossSectionSpec = "strip_rib_tip",
    cross_section2: gf.cross_section.CrossSectionSpec = "rib2",
    length: float = 10.0,
    npoints: int = 101,
    *,
    taper_cross_section: gt.ComponentSpecOrComponent,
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
    cross_section1 = gf.get_cross_section(cross_section1)
    cross_section2 = gf.get_cross_section(cross_section2)
    c = gf.Component("taper_cross_section_sine")
    taper = gf.get_cell(taper_cross_section)(
        cross_section1=cross_section1,
        cross_section2=cross_section2,
        length=length,
        npoints=npoints,
        width_type="sine",
    )
    c.add_ports((c << taper).ports)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def taper_cross_section_parabolic(
    cross_section1: gf.cross_section.CrossSectionSpec = "strip_rib_tip",
    cross_section2: gf.cross_section.CrossSectionSpec = "rib2",
    length: float = 10.0,
    npoints: int = 101,
    *,
    taper_cross_section: gt.ComponentSpecOrComponent,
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
    cross_section1 = gf.get_cross_section(cross_section1)
    cross_section2 = gf.get_cross_section(cross_section2)
    c = gf.Component("taper_cross_section_parabolic")
    taper = gf.get_cell(taper_cross_section)(
        cross_section1=cross_section1,
        cross_section2=cross_section2,
        length=length,
        npoints=npoints,
        width_type="parabolic",
    )
    c.add_ports((c << taper).ports)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
