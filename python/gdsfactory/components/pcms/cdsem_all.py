import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["cdsem_all"]


@gf.cell
def cdsem_all(
    dense_lines_width: float | None = 0.3,
    dense_lines_width_difference: float = 0.02,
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
