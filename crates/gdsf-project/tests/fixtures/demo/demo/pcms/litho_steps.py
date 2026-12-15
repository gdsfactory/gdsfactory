import gdsfactory as gf
from gdsfactory.component_functions.shapes.rectangle import rectangle
from gdsfactory.component_functions.texts.text import text
import gdsfactory.component_functions as cf


@gf.cell
def litho_steps(
    line_widths=(1.0, 2.0, 4.0, 8.0, 16.0), line_spacing=10.0, height=100.0, layer="WG"
):
    """Positive + negative tone linewidth test.

    used for lithography resolution test patterning
    based on phidl

    Args:
        line_widths: in um.
        line_spacing: in um.
        height: in um.
        layer: Specific layer to put the ruler geometry on.

    Notes:
        Positive/negative-tone linewidth test: a rotated `text` label of the
        widest line beside a row of `rectangle`s, one per width in `line_widths`.
    """
    return cf.litho_steps(
        line_widths=line_widths,
        line_spacing=line_spacing,
        height=height,
        layer=layer,
        rectangle="rectangle",
        text="text",
    )
