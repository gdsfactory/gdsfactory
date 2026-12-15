import gdsfactory as gf
from gdsfactory.component_functions.rings.ring_single import ring_single
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell(symbol="ring-single")
def ring_single_array(
    ring="ring_single",
    spacing=15.0,
    list_of_dicts=None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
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
    return cf.ring_single_array(
        ring=ring,
        spacing=spacing,
        list_of_dicts=list_of_dicts,
        cross_section=cross_section,
        straight="straight",
    )
