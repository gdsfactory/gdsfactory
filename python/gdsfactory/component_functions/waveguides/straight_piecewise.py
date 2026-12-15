"""waveguides.straight_piecewise: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions.layers import get_layer

__all__ = ["straight_piecewise"]


def straight_piecewise(
    x: tuple[float, ...] = (0.0, 1.0, 2.0),
    widths: Sequence[float] = (0.5, 1.0, 0.5),
    layer: gt.LayerSpec = "WG",
    sections: Sequence[tuple[gt.LayerSpec, float, float]] | None = None,
    port_names: tuple[str | None, str | None] = ("o1", "o2"),
    name: str = "core",
) -> gf.Component:
    """Create a component with a piecewise-defined straight waveguide.

    Args:
        x: X coordinates or a custom Path object.
        widths: Waveguide widths at each corresponding x.
        layer: Layer to extrude.
        sections: Additional cross-section sections to extrude.
        port_names: Port names for the waveguide.
        name: Name for the core (main) SectionSpec.

    Notes:
        A straight whose width varies piecewise with `x`, as gdsfactory9's
        `straight_piecewise`: the core varies, each `sections` band is a fixed
        `(layer, low, high)` offset section.
    """
    if len(x) != len(widths):
        raise ValueError("x and widths must have the same length")
    c = gf.Component("straight_piecewise")
    points = [(float(xi), 0.0) for xi in x]
    bands = [(get_layer(layer), -widths[0] / 2, widths[0] / 2)]
    for section_layer, low, high in sections or ():
        bands.append((get_layer(section_layer), low, high))
    cross_section = gf.CrossSection(name, bands)
    geometry.sweep_varying(
        c,
        points,
        list(widths),
        cross_section,
        0.0,
        0.0,
        ports=(port_names[0], port_names[1]),
    )
    return c
