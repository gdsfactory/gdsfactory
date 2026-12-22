"""pcms.cdsem_all: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["cdsem_all"]


def cdsem_all(
    dense_lines_width: float | None = 0.3,
    dense_lines_width_difference: float = 20e-3,
    dense_lines_gap: float = 0.3,
    dense_lines_labels: tuple[str, ...] = ("DL", "DM", "DH"),
    straight: gt.ComponentSpecOrComponent = "straight",
    bend90: gt.ComponentSpecOrComponent = "bend_circular",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    text: gt.ComponentSpecOrComponent = "text_rectangular",
    spacing: float = 5.0,
    cdsem_bend180: gt.ComponentSpecOrComponent = "cdsem_bend180",
    text_size: float = 1.0,
    widths: tuple[float, ...] = (0.4, 0.45, 0.5, 0.6, 0.8, 1.0),
    *,
    cdsem_straight: gt.ComponentSpecOrComponent,
    cdsem_straight_density: gt.ComponentSpecOrComponent,
) -> gf.Component:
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
        bend180_factory = gf.get_cell(cdsem_bend180)
        devices += [
            bend180_factory(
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
        density_factory = gf.get_cell(cdsem_straight_density)
        for w, g, label in (
            (dense_lines_width - d, dense_lines_gap - d, dense_lines_labels[0]),
            (dense_lines_width, dense_lines_gap, dense_lines_labels[1]),
            (dense_lines_width + d, dense_lines_gap + d, dense_lines_labels[2]),
        ):
            devices.append(
                density_factory(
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
