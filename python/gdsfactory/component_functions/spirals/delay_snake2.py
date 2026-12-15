"""spirals.delay_snake2: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions._profile import resolve_profile

__all__ = ["delay_snake2"]


def delay_snake2(
    length: float = 1600.0,
    length0: float = 0.0,
    length2: float = 0.0,
    n: int = 2,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    width: float | None = None,
    bend180: gt.ComponentSpecOrComponent = "bend_euler180",
    *,
    straight: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns Snake with a starting straight and 180 bends.

    Input faces west output faces east.

    Args:
        length: total length.
        length0: start length.
        length2: end length.
        n: number of loops.
        cross_section: cross_section spec.
        width: width of the waveguide. If None, it will use the width of the cross_section.
        bend180: ubend spec.

       | length0 | length1 |

    ```text
                 >---------|
                           | bend180.length
       |-------------------|
       |
       |------------------->------- |
                            length2
       |   delta_length    |        |
    ```

    Notes:
        A snake of `n` loops starting and ending with a straight, total length
        `length`. gdsfactory9 takes the 180 bend as a spec; here it is the demo's
        `bend_euler180`.
    """
    cross_section = resolve_profile(cross_section, width=width, default="strip")
    if n % 2:
        n = n // 2 * 2
    bend180_component = gf.get_component(bend180, cross_section=cross_section)
    delta_length = (
        length - length0 - length2 - n * bend180_component.info["length"]
    ) / (n + 1)
    length1 = delta_length - length0
    if length1 < 0:
        raise ValueError(
            "Snake is too short: reduce length0, increase the total length, or decrease n"
        )
    symbols = {
        "_": (
            gf.get_cell(straight)(length=length1, cross_section=cross_section),
            "o1",
            "o2",
        ),
        "-": (
            gf.get_cell(straight)(length=delta_length, cross_section=cross_section),
            "o1",
            "o2",
        ),
        ")": (bend180_component, "o2", "o1"),
        "(": (bend180_component, "o1", "o2"),
        ".": (
            gf.get_cell(straight)(length=length2, cross_section=cross_section),
            "o1",
            "o2",
        ),
    }
    sequence = "_)" + n // 2 * "-(-)"
    sequence = sequence[:-1] + "."
    c = gf.Component("delay_snake2")
    geometry.sequence(c, sequence, symbols)
    c.info["length"] = length
    return c
