from typing import Any

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["via_corner"]


# The default is the two metal profiles by **name**: a tuple of
# `(profile, orientations)` pairs holding the factory objects cannot be a
# declared parameter default (the store's schema holds primitives), and a name
# resolves through `get_cross_section` to the same profile gdsfactory9's
# `metal2`/`metal3` build.
@gf.cell
def via_corner(
    cross_section: tuple[
        tuple[gf.cross_section.CrossSectionSpec, tuple[int, ...]], ...
    ] = (
        ("metal2", (0, 180)),
        ("metal3", (90, 270)),
    ),
    vias: tuple[gt.ComponentSpecOrComponent] = ("via1",),
    layers_labels: tuple[str, ...] = ("m2", "m3"),
    **kwargs: Any,
) -> gf.Component:
    """Returns Corner via.

    Use in place of wire_corner to route between two layers.

    Args:
        cross_section: list of cross_section, orientation pairs.
        vias: vias to use to fill the rectangles.
        layers_labels: Labels to use for each layer.

    Notes:
        A corner via between two metal cross-sections: each profile's plate laid
        out as a `compass`, the smaller plate filled by the `vias`. As gdsfactory9's;
        `cross_section` pairs each profile with the orientations its port may take,
        and `kwargs` are cross-section settings.
    """
    return cf.via_corner(
        cross_section=cross_section,
        vias=vias,
        layers_labels=layers_labels,
        compass="compass",
        **kwargs,
    )
