import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["cutback_component", "cutback_component_mirror"]


@gf.cell
def cutback_component(
    component: gt.ComponentSpecOrComponent = "taper_0p5_to_3_l36",
    cols: int = 4,
    rows: int = 5,
    port1: str = "o1",
    port2: str = "o2",
    bend180: gt.ComponentSpecOrComponent = "bend_euler180",
    mirror: bool = False,
    mirror1: bool = False,
    mirror2: bool = False,
    straight_length: float | None = None,
    straight_length_pair: float | None = None,
    straight: gt.ComponentSpecOrComponent = "straight",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    radius: float | None = None,
) -> gf.Component:
    """Returns a daisy chain of components for measuring their loss.

    Works only for components with 2 ports (input, output).

    Args:
        component: for cutback.
        cols: number of columns.
        rows: number of rows.
        port1: name of first optical port.
        port2: name of second optical port.
        bend180: ubend.
        mirror: Flips component. Useful when 'o2' is the port that you want to route to.
        mirror1: mirrors first component.
        mirror2: mirrors second component.
        straight_length: length of the straight section between cutbacks.
        straight_length_pair: length of the straight section between each component pair.
        straight: straight spec.
        cross_section: specification (CrossSection, string or dict).
        radius: radius for the bends. Defaults to cross_section radius.

    Notes:
        A daisy chain of `component` for measuring loss, joined by `bend180`
        and `straight`. `port1`/`port2` are the two component ports; `mirror1`/
        `mirror2` flip the first/second component (gdsfactory9's `!`), `mirror`
        flips the return rows. `straight_length` is the interconnect's length (the
        bend's diameter when unset), `straight_length_pair` inserts an extra
        straight between each component pair, and `radius` overrides the
        cross-section's.
    """
    return cf.cutback_component(
        component=component,
        cols=cols,
        rows=rows,
        port1=port1,
        port2=port2,
        bend180=bend180,
        mirror=mirror,
        mirror1=mirror1,
        mirror2=mirror2,
        straight_length=straight_length,
        straight_length_pair=straight_length_pair,
        straight=straight,
        cross_section=cross_section,
        radius=radius,
    )


@gf.cell
def cutback_component_mirror(
    cols: int = 4,
    rows: int = 5,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """`cutback_component` with `mirror=True` (gdsfactory9's alias).

    Args:
        cols: number of columns.
        rows: number of rows.
        cross_section: specification (CrossSection, string or dict).
    """
    return cf.cutback_component_mirror(
        cols=cols,
        rows=rows,
        cross_section=cross_section,
        cutback_component="cutback_component",
    )
