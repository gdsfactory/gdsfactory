"""spirals.delay_snake_sbend: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["delay_snake_sbend"]


def delay_snake_sbend(
    length: float = 300.0,
    length1: float = 0.0,
    length4: float = 0.0,
    radius: float = 5.0,
    waveguide_spacing: float = 5.0,
    sbend_xsize: float = 100.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    sbend: gt.ComponentSpecOrComponent = "bend_s",
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    r"""Returns compact Snake with sbend in the middle.

    Input port faces west and output port faces east.

    Args:
        length: total length.
        length1: first straight section length in um.
        length4: fourth straight section length in um.
        radius: u bend radius in um.
        waveguide_spacing: waveguide pitch in um.
        sbend_xsize: sbend size.
        cross_section: cross_section spec.
        bend: bend spec.
        sbend: sbend spec.

    ```text
                         length1
         <----------------------------
               length2    spacing    |
                _______              |
               |        \            |
               |          \          | bend1 radius
               |            \sbend   |
          bend2|              \      |
               |                \    |
               |                  \__|
               |
               ---------------------->----------->
                   length3              length4
    ```

        We adjust length2 and length3

    Notes:
        A compact snake: a `bend_s` between two `bend_euler` 180s and four
        straights. gdsfactory9 takes the bend and sbend as components; here they
        are `bend_euler` and `bend_s`.
    """
    if length1 < 0 or length4 < 0:
        raise ValueError(f"length1 = {length1} and length4 = {length4} must be >= 0")
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("delay_snake_sbend")
    bend180_radius = (radius + waveguide_spacing) / 2
    bend_component = gf.get_cell(bend)(
        radius=bend180_radius, angle=180.0, cross_section=cross_section
    )
    sbend_component = gf.get_component(
        sbend, size=(sbend_xsize, radius), cross_section=cross_section
    )
    b1 = c << bend_component
    b2 = c << bend_component
    bs = (c << sbend_component).mirror()
    length23 = (
        length
        - 2 * bend_component.info["length"]
        - sbend_component.info["length"]
        - length1
        - length4
    )
    if abs(length23) < 1e-9:
        length23 = 0.0  # float error at the shortest possible length
    if length23 / 2 < 0:
        raise ValueError(
            f"length2 = {length23 / 2} < 0; reduce length1 or length4 or increase length"
        )
    s1 = c << gf.get_cell(straight)(length=length1, cross_section=cross_section)
    s2 = c << gf.get_cell(straight)(length=length23 / 2, cross_section=cross_section)
    s3 = c << gf.get_cell(straight)(length=length23 / 2, cross_section=cross_section)
    s4 = c << gf.get_cell(straight)(length=length4, cross_section=cross_section)
    b1.connect("o2", s1["o2"])
    bs.connect("o2", b1["o1"])
    s2.connect("o2", bs["o1"])
    b2.connect("o1", s2["o1"])
    s3.connect("o1", b2["o2"])
    s4.connect("o1", s3["o2"])
    c.add_port("o1", port=s1["o1"])
    c.add_port("o2", port=s4["o2"])
    c.info["length"] = (
        length1
        + length23
        + length4
        + 2 * bend_component.info["length"]
        + sbend_component.info["length"]
    )
    return c
