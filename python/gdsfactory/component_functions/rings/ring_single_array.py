"""rings.ring_single_array: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.rings.ring_single import ring_single
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip


def ring_single_array(
    ring="ring_single",
    spacing=15.0,
    list_of_dicts=None,
    cross_section="strip",
    *,
    straight,
):
    """Ring of single bus connected with straights.

    Args:
        ring: ring spec.
        spacing: between rings.
        list_of_dicts: settings for each ring.
        cross_section: spec.

    ```text
           ______               ______
          |      |             |      |
          |      |  length_y   |      |
          |      |             |      |
         --======-- spacing ----==gap==--
    ```

          length_x

    Notes:
        `ring`s in a row joined by `spacing` straights, one per entry of
        `list_of_dicts` (gdsfactory9's default two rings when unset).
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("ring_single_array")
    settings = list_of_dicts or (
        {"length_x": 10.0, "radius": 5.0},
        {"length_x": 20.0, "radius": 10.0},
    )
    first = previous = c << gf.get_component(
        ring, cross_section=cross_section, **settings[0]
    )
    wg = gf.get_cell(straight)(length=spacing, cross_section=cross_section)
    for ring_settings in settings[1:]:
        ring = c << gf.get_component(ring, cross_section=cross_section, **ring_settings)
        link = (c << wg).connect("o1", previous["o2"])
        ring.connect("o1", link["o2"])
        previous = ring
    c.add_port("o1", port=first["o1"])
    c.add_port("o2", port=previous["o2"])
    return c
