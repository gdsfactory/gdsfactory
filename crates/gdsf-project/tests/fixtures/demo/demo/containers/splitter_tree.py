#: `mzi1x2_2x2_heater` is implemented at `gdsfactory.components.mzis.mzi`
#: (its gdsfactory9 home); re-export it lazily so importing this module does not
#: pull the whole mzis category.
__all__ = ["mzi1x2_2x2_heater"]


def __getattr__(name: str):
    if name == "mzi1x2_2x2_heater":
        from gdsfactory.components.mzis.mzi import mzi1x2_2x2_heater

        return mzi1x2_2x2_heater
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


import gdsfactory as gf
from gdsfactory import routing
from gdsfactory.component_functions.containers._helpers import _as_component
from gdsfactory.component_functions.mmis.mmi1x2 import mmi1x2
from gdsfactory.component_functions.xsections import strip
import gdsfactory.component_functions as cf

@gf.cell
def splitter_tree(coupler="mmi1x2", noutputs=4, spacing=(90.0, 50.0), bend_s='bend_s', bend_s_xsize=0.0, cross_section: gf.cross_section.CrossSectionSpec="strip"):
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
    return cf.splitter_tree(coupler=coupler, noutputs=noutputs, spacing=spacing, bend_s=bend_s, bend_s_xsize=bend_s_xsize, cross_section=cross_section)

@gf.cell
def switch_tree():
    """gdsfactory's `switch_tree`: a `splitter_tree` of `mzi1x2_2x2_heater`s at
    a 500/100 spacing.

    Args:

             __|
          __|  |__
        _|  |__
         |__        dy

          dx
    """
    return cf.switch_tree(mzi1x2_2x2_heater="mzi1x2_2x2_heater", splitter_tree="splitter_tree")
