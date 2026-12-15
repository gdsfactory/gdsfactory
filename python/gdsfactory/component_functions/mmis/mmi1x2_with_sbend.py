"""mmis.mmi1x2_with_sbend: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from typing import Any

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _numerics
from gdsfactory.component_functions._geometry import straight_points, sweep_varying

__all__ = ["mmi1x2_with_sbend", "mmi_widths"]


def _mmi_widths() -> tuple[Any, ...]:
    """The `mmi1x2_with_sbend` core profile: gdsfactory9's cubic interpolation of
    its 13 widths, sampled at 100 points."""
    base = np.array([0.5, 0.5, 0.6, 0.7, 0.9, 1.26, 1.4, 1.4, 1.4, 1.4, 1.31, 1.2, 1.2])
    xold = np.linspace(0, 1, len(base))
    return _numerics.cubic_spline(xold, base, np.linspace(0, 1, 100)).tolist()


def mmi1x2_with_sbend(
    with_sbend: bool = True,
    s_bend: str = "bend_s",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns 1x2 splitter for Cband.

    <https://opg.optica.org/oe/fulltext.cfm?uri=oe-21-1-1310&id=248418>

    Args:
        with_sbend: add sbend.
        s_bend: S-bend spec.
        cross_section: spec.

    Notes:
        A 1x2 splitter with a cubic width profile and optional S-bends, as
        gdsfactory9's `mmi1x2_with_sbend`.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mmi1x2_with_sbend")
    sweep_varying(
        c, straight_points(2.0, 100), _mmi_widths(), cross_section, 0.0, 0.0, ports=None
    )

    stub = gf.get_cell(straight)(length=0.25, cross_section=cross_section)
    sl = c << stub
    sl.center = (-0.125, 0.0)
    s_topr = c << stub
    s_topr.center = (2.125, 0.35)
    s_botr = c << stub
    s_botr.center = (2.125, -0.35)

    if with_sbend:
        sbend = gf.get_component(s_bend, cross_section=cross_section)
        top_sbend = c << sbend
        bot_sbend = c << sbend
        top_sbend.connect("o1", s_topr["o2"])
        bot_sbend.connect("o1", s_botr["o2"], mirror=True)
        c.add_port("o1", port=sl["o1"])
        c.add_port("o2", port=top_sbend["o2"])
        c.add_port("o3", port=bot_sbend["o2"])
    else:
        c.add_port("o1", port=sl["o1"])
        c.add_port("o2", port=s_topr["o2"])
        c.add_port("o3", port=s_botr["o2"])

    c.flatten()
    return c


# gdsfactory's public name for the profile helper above.
mmi_widths = _mmi_widths
