import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["delay_snake"]


@gf.cell(symbol="sbend")
def delay_snake(
    length: float = 1600.0,
    length0: float = 0.0,
    length2: float = 0.0,
    n: int = 2,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    width: float | None = None,
    bend180: gt.ComponentSpecOrComponent = "bend_euler180",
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
    return cf.delay_snake(
        length=length,
        length0=length0,
        length2=length2,
        n=n,
        cross_section=cross_section,
        width=width,
        bend180=bend180,
        straight="straight",
    )
