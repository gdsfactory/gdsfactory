from collections.abc import Sequence
from typing import Any

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["ring_single_array"]


@gf.cell(symbol="ring-single")
def ring_single_array(
    ring: gt.ComponentSpecOrComponent = "ring_single",
    spacing: float = 15.0,
    list_of_dicts: Sequence[dict[str, Any]] | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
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
