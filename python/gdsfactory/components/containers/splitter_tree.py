import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt
from gdsfactory.components.mzis.mzi import mzi1x2_2x2_heater

__all__ = ["mzi1x2_2x2_heater", "splitter_tree", "switch_tree"]


@gf.cell
def splitter_tree(
    coupler: gt.ComponentSpecOrComponent = "mmi1x2",
    noutputs: int = 4,
    spacing: tuple[float, float] = (90.0, 50.0),
    bend_s: gt.ComponentSpecOrComponent = "bend_s",
    bend_s_xsize: float | None = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Tree of power splitters.

    Args:
        coupler: coupler factory.
        noutputs: number of outputs.
        spacing: x, y spacing between couplers.
        bend_s: Sbend function for termination.
        bend_s_xsize: xsize for the sbend.
        cross_section: cross_section.

             __|
          __|  |__
        _|  |__
         |__        dy

          dx

    Notes:
        A binary tree of `coupler`s, `noutputs` wide, each pair in a column
        joined from the one before by a `route_bundle`; the last column ends in
        `bend_s` S-bends.
    """
    return cf.splitter_tree(
        coupler=coupler,
        noutputs=noutputs,
        spacing=spacing,
        bend_s=bend_s,
        bend_s_xsize=bend_s_xsize,
        cross_section=cross_section,
    )


@gf.cell
def switch_tree() -> gf.Component:
    """gdsfactory9's `switch_tree`: a `splitter_tree` of `mzi1x2_2x2_heater`s at
    a 500/100 spacing.

    Args:

             __|
          __|  |__
        _|  |__
         |__        dy

          dx
    """
    return cf.switch_tree(
        mzi1x2_2x2_heater="mzi1x2_2x2_heater", splitter_tree="splitter_tree"
    )
