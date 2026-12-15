import gdsfactory as gf
from gdsfactory.component_functions.pcms.cdsem_bend180 import cdsem_bend180
from gdsfactory.component_functions.pcms.cdsem_straight import cdsem_straight
from gdsfactory.component_functions.pcms.cdsem_straight_density import (
    cdsem_straight_density,
)
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf


@gf.cell
def cdsem_all(
    dense_lines_width=0.3,
    dense_lines_width_difference=0.02,
    dense_lines_gap=0.3,
    dense_lines_labels=("DL", "DM", "DH"),
    straight="straight",
    bend90="bend_circular",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    text="text_rectangular",
    spacing=5.0,
    cdsem_bend180="cdsem_bend180",
    text_size=1.0,
    widths=(0.4, 0.45, 0.5, 0.6, 0.8, 1.0),
):
    """Column with all optical PCMs.

    Args:
        dense_lines_width: in um.
        dense_lines_width_difference: in um.
        dense_lines_gap: in um.
        dense_lines_labels: strings.
        straight: spec.
        bend90: spec.
        cross_section: spec.
        text: spec.
        spacing: from group to group.
        cdsem_bend180: spec.
        text_size: in um.
        widths: for straight lines.

    Notes:
        The CD-SEM set stacked `spacing` apart: a `cdsem_straight`, a
        `cdsem_bend180` per width in `widths`, and three `cdsem_straight_density`
        blocks (`dense_lines_labels`) about `dense_lines_width`.
    """
    return cf.cdsem_all(
        dense_lines_width=dense_lines_width,
        dense_lines_width_difference=dense_lines_width_difference,
        dense_lines_gap=dense_lines_gap,
        dense_lines_labels=dense_lines_labels,
        straight=straight,
        bend90=bend90,
        cross_section=cross_section,
        text=text,
        spacing=spacing,
        cdsem_bend180=cdsem_bend180,
        text_size=text_size,
        widths=widths,
        cdsem_straight="cdsem_straight",
        cdsem_straight_density="cdsem_straight_density",
    )
