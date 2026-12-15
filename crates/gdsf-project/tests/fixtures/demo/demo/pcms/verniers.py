import gdsfactory as gf
from gdsfactory.component_functions.waveguides.straight import straight
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def verniers(
    widths=(0.1, 0.2, 0.3, 0.4, 0.5),
    gap=0.1,
    xsize=100.0,
    layer_label="TEXT",
    straight="straight",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
):
    """Returns a component with verniers.

    Args:
        widths: list of widths.
        gap: gap between verniers.
        xsize: size of the component.
        layer_label: layer for the labels.
        straight: straight function.
        cross_section: cross_section spec.

    Notes:
        A stack of `straight` bars of `widths`, `gap` apart, each labelled in nm
        on `layer_label`.
    """
    return cf.verniers(
        widths=widths,
        gap=gap,
        xsize=xsize,
        layer_label=layer_label,
        straight=straight,
        cross_section=cross_section,
    )
