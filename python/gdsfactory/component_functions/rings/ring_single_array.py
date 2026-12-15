"""rings.ring_single_array: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Mapping, Sequence

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["ring_single_array"]


def ring_single_array(
    ring: gt.ComponentSpecOrComponent = "ring_single",
    spacing: float = 15.0,
    list_of_dicts: Sequence[dict[str, object]] | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    straight: gt.ComponentSpecOrComponent,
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("ring_single_array")
    settings = list_of_dicts or (
        {"length_x": 10.0, "radius": 5.0},
        {"length_x": 20.0, "radius": 10.0},
    )

    def build_ring(values: Mapping[str, object]) -> gf.Component:
        from gdsfactory._resolve import _overrides

        kwargs = dict(values)
        return gf.get_component(
            ring, cross_section=cross_section, settings=_overrides(kwargs), **kwargs
        )

    first = previous = c << build_ring(settings[0])
    wg = gf.get_cell(straight)(length=spacing, cross_section=cross_section)
    for ring_settings in settings[1:]:
        current = c << build_ring(ring_settings)
        link = (c << wg).connect("o1", previous["o2"])
        current.connect("o1", link["o2"])
        previous = current
    c.add_port("o1", port=first["o1"])
    c.add_port("o2", port=previous["o2"])
    return c
