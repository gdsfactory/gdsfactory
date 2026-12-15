from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["mzit", "mzit_lattice"]


@gf.cell(symbol="mzi-folded")
def mzit(
    w0: float = 0.5,
    w1: float = 0.45,
    w2: float = 0.55,
    dy: float = 2.0,
    delta_length: float = 10.0,
    length: float = 1.0,
    coupler_length1: float = 5.0,
    coupler_length2: float = 10.0,
    coupler_gap1: float = 0.2,
    coupler_gap2: float = 0.3,
    taper: gt.ComponentSpecOrComponent = "taper",
    taper_length: float = 5.0,
    bend90: gt.ComponentSpecOrComponent = "bend_euler",
    straight: gt.ComponentSpecOrComponent = "straight",
    coupler1: gt.ComponentSpecOrComponent = "coupler",
    coupler2: gt.ComponentSpecOrComponent = "coupler",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""Mzi tolerant to fabrication variations.

    based on Yufei Xing thesis
    <http://photonics.intec.ugent.be/publications/PhD.asp?ID=250>

    Args:
        w0: input waveguide width (um).
        w1: narrow waveguide width (um).
        w2: wide waveguide width (um).
        dy: port to port vertical spacing.
        delta_length: length difference between arms (um).
        length: shared length for w1 and w2.
        coupler_length1: length of coupler1.
        coupler_length2: length of coupler2.
        coupler_gap1: coupler1.
        coupler_gap2: coupler2.
        taper: taper spec.
        taper_length: from w0 to w1.
        bend90: bend spec.
        straight: spec.
        coupler1: coupler1 spec (optional).
        coupler2: coupler2 spec.
        cross_section: cross_section spec.

    ```text
                           cp1
            4   2 __                  __  3___w0_t2   _w2___
                    \                /                      \
                     \    length1   /                        |
                      ============== gap1                    |
                     /              \                        |
                  __/                \_____w0___t1   _w1     |
            3   1                        4               \   |
                                                         |   |
            2   2                                        |   |
                  __                  __w0____t1____w1___/   |
                    \                /                       |
                     \    length2   /                        |
                      ============== gap2                    |
                     /               \                       |                       |
                  __/                 \ E0_w0__t2 __w1______/
            1   1
                           cp2
    ```

    Notes:
        A Mach-Zehnder of two `coupler`s whose arms are `w1` and `w2` wide (the
        couplers' ports `w0`), the outer arm `delta_length` longer, folded back
        on itself by Euler bends.

        gdsfactory9's takes its taper, bend, straight and couplers as components; here
        they are resolved by name through the demo's `get_component`, and
        `coupler1=None` leaves the outer coupler off (its arms' ports are then the
        component's `o3`/`o4`).
    """
    return cf.mzit(
        w0=w0,
        w1=w1,
        w2=w2,
        dy=dy,
        delta_length=delta_length,
        length=length,
        coupler_length1=coupler_length1,
        coupler_length2=coupler_length2,
        coupler_gap1=coupler_gap1,
        coupler_gap2=coupler_gap2,
        taper=taper,
        taper_length=taper_length,
        bend90=bend90,
        straight=straight,
        coupler1=coupler1,
        coupler2=coupler2,
        cross_section=cross_section,
    )


@gf.cell(symbol="mzi-folded")
def mzit_lattice(
    coupler_lengths: Sequence[float] = (10.0, 20.0),
    coupler_gaps: Sequence[float] = (0.2, 0.3),
    delta_lengths: Sequence[float] = (10.0,),
    mzi: gt.ComponentSpecOrComponent = "mzit",
) -> gf.Component:
    r"""Mzi fab tolerant lattice filter.

    Args:
        coupler_lengths: list of coupler lengths, in um. One per coupler.
        coupler_gaps: list of coupler gaps, in um. One per coupler.
        delta_lengths: list of length differences between the MZI arms, in um. One per MZI, so one less than the number of couplers.
        mzi: MZI component spec.

    ```text
                    cp1
    o4  o2 __                  __ o3___w0_t2   _w2___
             \                /                      \
                     \    length1   /                        |
               ============== gap1                    |
              /              \                        |
           __/                \_____w0___t1   _w1     |
    o3  o1                       o4               \   | .
                     ...                          |   | .
    o2  o2                    o3                  |   | .
           __                  _____w0___t1___w1__/   |
             \                /                       |
              \    lengthN   /                        |
               ============== gapN                    |
              /               \                       |
           __/                 \_                     |
    o1  o1                      \___w0___t2___w1_____/
                    cpN       o4
    ```

    Notes:
        A lattice of `mzit`s: `coupler_lengths`/`coupler_gaps` per coupler and
        `delta_lengths` per stage. gdsfactory9 takes the mzi as a spec; here it is
        resolved through the demo's `get_component`. Every stage after the first is
        an `mzit` with `coupler1=None`, alternate ones mirrored.
    """
    return cf.mzit_lattice(
        coupler_lengths=coupler_lengths,
        coupler_gaps=coupler_gaps,
        delta_lengths=delta_lengths,
        mzi=mzi,
    )
