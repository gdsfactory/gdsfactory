"""pcms.litho_calipers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["litho_calipers"]


def litho_calipers(
    notch_size: tuple[float, float] = (2.0, 5.0),
    notch_spacing: float = 2.0,
    num_notches: int = 11,
    offset_per_notch: float = 0.1,
    row_spacing: float = 0.0,
    layer1: gt.LayerSpec = "WG",
    layer2: gt.LayerSpec = "SLAB150",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Vernier caliper structure to test lithography alignment.

    Only the middle finger is aligned and the rest are offset.
    adapted from phidl

    Args:
        notch_size: [xwidth, yheight].
        notch_spacing: in um.
        num_notches: number of notches.
        offset_per_notch: in um.
        row_spacing: 0
        layer1: layer.
        layer2: layer.

    Notes:
        Calipers: a row of notches on `layer1` over a row on `layer2`, each
        `offset_per_notch` further off than the last, with a tall notch at the
        centre of each row.
    """
    notch_size_x, notch_size_y = notch_size
    c = gf.Component("litho_calipers")
    centre = num_notches
    r1 = gf.get_cell(rectangle)(size=(notch_size_x, notch_size_y), layer=layer1)
    r2 = gf.get_cell(rectangle)(size=(notch_size_x, notch_size_y), layer=layer2)
    pitch = notch_size_x + notch_spacing
    for i in range(num_notches * 2 + 1):
        if i == centre:
            (c << r1).movex(i * pitch).movey(notch_size_y)
            (c << r2).movex(i * pitch + offset_per_notch * (centre - i)).movey(
                -2 * notch_size_y - row_spacing
            )
        (c << r1).movex(i * pitch)
        (c << r2).movex(i * pitch + offset_per_notch * (centre - i)).movey(
            -notch_size_y - row_spacing
        )
    return c
