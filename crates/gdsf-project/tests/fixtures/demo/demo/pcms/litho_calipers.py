import gdsfactory as gf
from gdsfactory.component_functions.shapes.rectangle import rectangle
import gdsfactory.component_functions as cf


@gf.cell
def litho_calipers(
    notch_size=(2.0, 5.0),
    notch_spacing=2.0,
    num_notches=11,
    offset_per_notch=0.1,
    row_spacing=0.0,
    layer1="WG",
    layer2="SLAB150",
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
    return cf.litho_calipers(
        notch_size=notch_size,
        notch_spacing=notch_spacing,
        num_notches=num_notches,
        offset_per_notch=offset_per_notch,
        row_spacing=row_spacing,
        layer1=layer1,
        layer2=layer2,
        rectangle="rectangle",
    )
