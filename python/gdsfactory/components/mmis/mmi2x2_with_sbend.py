import gdsfactory as gf
import gdsfactory.component_functions as cf

__all__ = ["mmi2x2_with_sbend"]


@gf.cell(symbol="mmi2x2")
def mmi2x2_with_sbend(
    with_sbend: bool = True,
    s_bend: str = "bend_s",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns mmi2x2 for Cband.

    C_band 2x2MMI in 220nm thick silicon
    <https://opg.optica.org/oe/fulltext.cfm?uri=oe-25-23-28957&id=376719>

    Args:
        with_sbend: add sbend.
        s_bend: S-bend function.
        cross_section: spec.

    Notes:
        A compact 2x2 MMI: a section whose width steps through a five-point
        profile, 0.5 -> 0.7 um tapers at its four corners, and (`with_sbend`)
        an S-bend on each taper. `o1`/`o2` west, `o3`/`o4` east.
    """
    return cf.mmi2x2_with_sbend(
        with_sbend=with_sbend, s_bend=s_bend, cross_section=cross_section, taper="taper"
    )
