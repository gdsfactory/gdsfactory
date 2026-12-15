"""pcms.litho_calipers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.shapes.rectangle import rectangle


def litho_calipers(
    notch_size=(2.0, 5.0),
    notch_spacing=2.0,
    num_notches=11,
    offset_per_notch=0.1,
    row_spacing=0.0,
    layer1="WG",
    layer2="SLAB150",
    *,
    rectangle,
):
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
