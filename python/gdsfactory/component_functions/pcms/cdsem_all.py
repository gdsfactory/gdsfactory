"""pcms.cdsem_all: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.pcms.cdsem_bend180 import cdsem_bend180
from gdsfactory.component_functions.pcms.cdsem_straight import cdsem_straight
from gdsfactory.component_functions.pcms.cdsem_straight_density import (
    cdsem_straight_density,
)
from gdsfactory.component_functions.xsections import strip


def cdsem_all(
    dense_lines_width=0.3,
    dense_lines_width_difference=20e-3,
    dense_lines_gap=0.3,
    dense_lines_labels=("DL", "DM", "DH"),
    straight="straight",
    bend90="bend_circular",
    cross_section="strip",
    text="text_rectangular",
    spacing=5.0,
    cdsem_bend180="cdsem_bend180",
    text_size=1.0,
    widths=(0.4, 0.45, 0.5, 0.6, 0.8, 1.0),
    *,
    cdsem_straight,
    cdsem_straight_density,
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("cdsem_all")
    devices = [gf.get_cell(cdsem_straight)(widths=widths, cross_section=cross_section)]
    if bend90:
        devices += [
            gf.get_cell(cdsem_bend180)(
                width=width,
                straight=straight,
                bend90=bend90,
                cross_section=cross_section,
                text=text,
                text_size=text_size,
            )
            for width in widths
        ]
    if dense_lines_width:
        d = dense_lines_width_difference
        for w, g, label in (
            (dense_lines_width - d, dense_lines_gap - d, dense_lines_labels[0]),
            (dense_lines_width, dense_lines_gap, dense_lines_labels[1]),
            (dense_lines_width + d, dense_lines_gap + d, dense_lines_labels[2]),
        ):
            devices.append(
                gf.get_cell(cdsem_straight_density)(
                    widths=(w,) * 10,
                    gaps=(g,) * 10,
                    label=label,
                    text=text,
                    text_size=text_size,
                    cross_section=cross_section,
                )
            )
    ymin = 0.0
    for device in devices:
        ref = c << device
        ref.xmin = 0
        ref.ymin = ymin
        ymin += ref.ysize + spacing
    return c
