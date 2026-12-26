import gdsfactory as gf
import gdsfactory.component_functions as cf

__all__ = ["coupler_bent", "coupler_bent_half"]


@gf.cell(symbol="coupler-bent")
def coupler_bent_half(
    gap: float = 0.2,
    radius: float = 26.0,
    length: float = 8.6,
    width1: float = 0.4,
    width2: float = 0.4,
    length_straight: float = 10.0,
    length_straight_exit: float = 18.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns Broadband SOI curved / straight directional coupler.

    Args:
        gap: gap.
        radius: radius coupling.
        length: coupler_length.
        width1: width1.
        width2: width2.
        length_straight: input and output straight length.
        length_straight_exit: length straight exit.
        cross_section: the profile of both guides, at `width1` and `width2`.

    Notes:
        Half of a bent directional coupler: an outer guide of `width1` and an
        inner of `width2` bending down together over `length` of arc, then
        parting, the inner one bending away. Ports `o1`/`o2` at the outer/inner
        starts, `o3`/`o4` at their ends.
    """
    return cf.coupler_bent_half(
        gap=gap,
        radius=radius,
        length=length,
        width1=width1,
        width2=width2,
        length_straight=length_straight,
        length_straight_exit=length_straight_exit,
        cross_section=cross_section,
    )


@gf.cell(symbol="coupler-bent")
def coupler_bent(
    gap: float = 0.2,
    radius: float = 26.0,
    length: float = 8.6,
    width1: float = 0.4,
    width2: float = 0.4,
    length_straight: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns Broadband SOI curved / straight directional coupler.

    based on: <https://doi.org/10.1038/s41598-017-07618-6>.

    Args:
        gap: gap.
        radius: radius coupling.
        length: coupler_length.
        width1: width1.
        width2: width2.
        length_straight: input and output straight length.
        cross_section: the profile of both guides, at `width1` and `width2`.

    Notes:
        A bent directional coupler: two `coupler_bent_half`s joined back to
        back, the left one mirrored.
    """
    return cf.coupler_bent(
        gap=gap,
        radius=radius,
        length=length,
        width1=width1,
        width2=width2,
        length_straight=length_straight,
        cross_section=cross_section,
        coupler_bent_half="coupler_bent_half",
    )
