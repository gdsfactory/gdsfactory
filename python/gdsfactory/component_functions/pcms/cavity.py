"""pcms.cavity: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["cavity"]


def cavity(
    length: float = 0.1,
    gap: float = 0.2,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    component: gt.ComponentSpecOrComponent = "dbr",
    coupler: gt.ComponentSpecOrComponent = "coupler",
) -> gf.Component:
    r"""Returns  cavity from a coupler and a mirror.

    connects the W0 port of the mirror to E1 and W1 coupler ports
    creating a resonant cavity

    Args:
        length: coupler length.
        gap: coupler gap.
        cross_section:
        component: mirror.
        coupler: coupler library.

    ```text
      ml (mirror left)              mr (mirror right)
       |                               |
       |o1 - o2__             __o3 - o1|
       |         \           /         |
                  \         /
                ---=========---
         o1  o1    length      o4    o2
    ```

    Notes:
        A Fabry-Perot cavity: a `coupler` whose two inner ends are closed by
        `component` mirrors; ports `o1` and `o2` the coupler's outer ends.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("cavity")
    mirror = gf.get_cell(component)()
    cr = c << gf.get_cell(coupler)(length=length, gap=gap, cross_section=cross_section)
    (c << mirror).connect("o1", cr["o2"])
    (c << mirror).connect("o1", cr["o3"])
    c.add_port("o1", port=cr["o1"])
    c.add_port("o2", port=cr["o4"])
    return c
