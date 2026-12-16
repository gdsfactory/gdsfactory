import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["litho_steps"]


@gf.cell
def litho_steps(
    line_widths: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0),
    line_spacing: float = 10.0,
    height: float = 100.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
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
        rectangle=gf.c.rectangle,
        text="text",
    )
