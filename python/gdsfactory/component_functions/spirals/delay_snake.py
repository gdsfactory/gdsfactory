"""spirals.delay_snake: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions._profile import resolve_profile

__all__ = ["delay_snake"]


def delay_snake(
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
    r"""Returns Snake with a starting bend and 180 bends.

    Args:
        length: total length.
        length0: start length.
        length2: end length.
        n: number of loops.
        cross_section: cross_section spec.
        width: width of the waveguide. If None, it will use the width of the cross_section.
        bend180: ubend spec.

                 | length0   |

    ```text
                 >---------\
                            \bend180.info['length']
                            /
       |-------------------/
       |
       |------------------->------->|
                            length2
       |   delta_length    |        |
    ```

    Notes:
        A snake of `n` loops: `bend_euler180`s joined by straights, the total
        length `length`. gdsfactory9 takes the 180 bend as a spec; here it is the
        demo's `bend_euler180`, placed with `demo._geometry.sequence`.
    """
    cross_section = resolve_profile(cross_section, width=width, default="strip")
    if n % 2:
        n = n // 2 * 2
    bend180_component = gf.get_component(bend180, cross_section=cross_section)
    delta_length = (
        length - length0 - length2 - n * bend180_component.info["length"]
    ) / n
    if delta_length < 0:
        raise ValueError(
            "Snake is too short: reduce length0, increase the total length, or decrease n"
        )
    symbols = {
        "_": (
            gf.get_cell(straight)(length=length0, cross_section=cross_section),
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
    sequence = f"{sequence[:-1]}."
    c = gf.Component("delay_snake")
    geometry.sequence(c, sequence, symbols)
    c.info["length"] = length
    return c
