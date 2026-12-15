"""tapers.taper_cross_section: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import numpy as np

from gdsfactory.component_functions._geometry import transition_sweep
from gdsfactory.component_functions.xsections import rib2, strip_rib_tip


def taper_cross_section(
    cross_section1="strip_rib_tip",
    cross_section2="rib2",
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
    cross_section1 = gf.get_cross_section(cross_section1)
    cross_section2 = gf.get_cross_section(cross_section2)
    from gdsfactory.component_functions.tapers._helpers import _resolve

    cross_section1 = _resolve(cross_section1)
    cross_section2 = _resolve(cross_section2)
    if exclude_layers:
        from gdsfactory.pdk import get_layer_tuple

        excluded = {get_layer_tuple(layer) for layer in exclude_layers}

        def _filter(xs):
            kept = [
                index
                for index, band in enumerate(xs.bands())
                if index == 0 or band[0] not in excluded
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
                [0],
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
    transition_sweep(c, points, cross_section1, cross_section2, kind, kind, 0, 0)
    return c


def taper_cross_section_linear(
    cross_section1="strip_rib_tip",
    cross_section2="rib2",
    length=10.0,
    npoints=2,
    *,
    taper_cross_section,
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
    cross_section1="strip_rib_tip",
    cross_section2="rib2",
    length=10.0,
    npoints=101,
    *,
    taper_cross_section,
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
    cross_section1="strip_rib_tip",
    cross_section2="rib2",
    length=10.0,
    npoints=101,
    *,
    taper_cross_section,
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
