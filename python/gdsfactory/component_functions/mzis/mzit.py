"""mzis.mzit: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import add_clockwise
from gdsfactory.component_functions.xsections import strip

__all__ = ["mzit", "mzit_lattice"]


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
    cross_section = gf.get_cross_section(cross_section)
    if delta_length < 4 * dy:
        raise ValueError(f"delta_length={delta_length} must be at least {4 * dy}")
    c = gf.Component("mzit")

    profiles: dict[float, object] = {}
    runs: dict[tuple[float, float], gf.Component] = {}

    def strip_profile(width: float) -> object:
        profile = profiles.get(width)
        if profile is None:
            profile = profiles[width] = strip(width=width)
        return profile

    def tapered(width1: float, width2: float) -> gf.Instance:
        return c << gf.get_component(
            taper,
            width1=width1,
            width2=width2,
            length=taper_length,
            cross_section=cross_section,
        )

    def run(width: float, run_length: float) -> gf.Instance:
        key = (width, run_length)
        component = runs.get(key)
        if component is None:
            component = runs[key] = gf.get_component(
                straight, length=run_length, cross_section=strip_profile(width)
            )
        return c << component

    cp2 = c << gf.get_component(
        coupler2,
        length=coupler_length2,
        gap=coupler_gap2,
        dy=dy,
        cross_section=cross_section,
    )
    # Inner arm, w1.
    t1 = tapered(w0, w1).connect("o1", cp2["o3"])
    b1 = gf.get_component(bend90, cross_section=strip_profile(w1))
    b1b = (c << b1).connect("o1", t1["o2"])
    b1t = (c << b1).connect("o1", b1b["o2"])
    t3b = tapered(w1, w2).connect("o1", b1t["o2"])
    wgs2 = run(w2, length).connect("o1", t3b["o2"])
    t20i = tapered(w2, w0).connect("o1", wgs2["o2"])
    # Outer arm, w2.
    t2 = tapered(w0, w2).connect("o1", cp2["o4"])
    dx = (delta_length - 2 * dy) / 2
    wg2b = run(w2, dx).connect("o1", t2["o2"])
    b2 = gf.get_component(bend90, cross_section=strip_profile(w2))
    b2b = (c << b2).connect("o1", wg2b["o2"])
    wg2y = run(w2, 2 * dy).connect("o1", b2b["o2"])
    b2t = (c << b2).connect("o1", wg2y["o2"])
    wg2t = run(w2, dx).connect("o1", b2t["o2"])
    t3t = tapered(w2, w1).connect("o1", wg2t["o2"])
    wgs1 = run(w1, length).connect("o1", t3t["o2"])
    t20o = tapered(w1, w0).connect("o1", wgs1["o2"])
    if coupler1 is not None:
        cp1 = c << gf.get_component(
            coupler1,
            length=coupler_length1,
            gap=coupler_gap1,
            dy=dy,
            cross_section=cross_section,
        )
        cp1.connect("o3", t20o["o2"])
        cp1.connect("o4", t20i["o2"])
        outer = [cp1["o2"], cp1["o1"]]
    else:
        outer = [t20o["o2"], t20i["o2"]]
    add_clockwise(c, [*outer, cp2["o2"], cp2["o1"]])
    return c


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
    if len(coupler_lengths) != len(coupler_gaps):
        raise ValueError("coupler_lengths and coupler_gaps must be the same length")
    if len(coupler_lengths) != len(delta_lengths) + 1:
        raise ValueError("coupler_lengths must be one longer than delta_lengths")
    c = gf.Component("mzit_lattice")

    cp1 = coupler0 = c << gf.get_component(
        mzi,
        coupler_gap1=coupler_gaps[0],
        coupler_gap2=coupler_gaps[1],
        coupler_length1=coupler_lengths[0],
        coupler_length2=coupler_lengths[1],
        delta_length=delta_lengths[0],
    )
    couplers = [
        c
        << gf.get_component(
            mzi,
            coupler_gap2=gap,
            coupler_length2=length,
            coupler1=None,
            delta_length=delta_length,
        )
        for length, gap, delta_length in zip(
            coupler_lengths[2:], coupler_gaps[2:], delta_lengths[1:]
        )
    ]
    for i, coupler in enumerate(couplers):
        if i % 2 == 0:
            coupler.mirror()
        coupler.connect("o3", coupler0["o1"])
        coupler.connect("o4", coupler0["o2"])
        coupler0 = coupler
    c.add_port("o1", port=coupler0["o1"])
    c.add_port("o2", port=coupler0["o2"])
    c.add_port("o3", port=cp1["o3"])
    c.add_port("o4", port=cp1["o4"])
    return c
