"""couplers.coupler_full: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import add_clockwise
from gdsfactory.component_functions.tapers._helpers import core
from gdsfactory.component_functions.xsections import strip

__all__ = ["coupler_full"]


def coupler_full(
    coupling_length: float = 40.0,
    dx: float = 10.0,
    dy: float = 4.8,
    gap: float = 0.5,
    dw: float = 0.1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    width: float | None = None,
    *,
    bend_s: gt.ComponentSpecOrComponent,
    taper: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Adiabatic Full coupler.

    Design based on asymmetric adiabatic full
    coupler designs, such as the one reported in 'Integrated Optic Adiabatic
    Devices on Silicon' by Y. Shani, et al (IEEE Journal of Quantum
    Electronics, Vol. 27, No. 3 March 1991).

    1. is the first half of the input S-bend straight where the
    input straights widths taper by +dw and -dw,
    2. is the second half of the S-bend straight with constant,
    unbalanced widths,
    3. is the coupling region where the straights from unbalanced widths to
    balanced widths to reverse polarity unbalanced widths,
    4. is the fixed width straight that curves away from the coupling region,
    5.is the final curve where the straights taper back to the regular width
    specified in the straight template.

    Args:
        coupling_length: Length of the coupling region in um.
        dx: Length of the bend regions in um.
        dy: Port-to-port distance between the bend regions in um.
        gap: Distance between the two straights in um.
        dw: delta width. Top arm tapers to width - dw, bottom to width + dw in um.
        cross_section: cross-section spec.
        width: width of the waveguide. If None, it will use the width of the cross_section.

    Notes:
        An adiabatic full coupler: two guides `dw` wider and narrower than the
        profile taper past each other over `coupling_length`, `gap` apart, with
        S-bends fanning in and out to `dy`.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("coupler_full")
    _, width = core(cross_section) if width is None else (None, width)
    wide, narrow = width + dw, width - dw
    xs_wide, xs_narrow = strip(width=wide), strip(width=narrow)
    taper_top = c << gf.get_cell(taper)(
        length=coupling_length, width1=wide, width2=narrow, cross_section=cross_section
    )
    taper_bottom = c << gf.get_cell(taper)(
        length=coupling_length, width1=narrow, width2=wide, cross_section=cross_section
    )
    in_top = (
        c
        << gf.get_cell(bend_s)(size=(dx, (dy - gap - wide) / 2), cross_section=xs_wide)
    ).movey((wide + gap) / 2)
    in_bottom = (
        c
        << gf.get_cell(bend_s)(
            size=(dx, (-dy + gap + narrow) / 2), cross_section=xs_narrow
        )
    ).movey(-(narrow + gap) / 2)
    taper_top.connect("o1", in_top["o1"], allow_width_mismatch=True)
    taper_bottom.connect("o1", in_bottom["o1"], allow_width_mismatch=True)
    out_top = c << gf.get_cell(bend_s)(
        size=(dx, (dy - gap - wide) / 2), cross_section=xs_narrow
    )
    out_bottom = c << gf.get_cell(bend_s)(
        size=(dx, (-dy + gap + narrow) / 2), cross_section=xs_wide
    )
    out_top.connect("o2", taper_top["o2"], mirror=True, allow_width_mismatch=True)
    out_bottom.connect("o2", taper_bottom["o2"], mirror=True, allow_width_mismatch=True)
    add_clockwise(c, [in_bottom["o2"], in_top["o2"], out_top["o1"], out_bottom["o1"]])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c
