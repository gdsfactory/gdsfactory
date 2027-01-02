"""mzis.mzi_lattice: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import (
    _coincide,
    add_clockwise,
    add_numbered_ports,
)

__all__ = ["mzi_lattice", "mzi_lattice_mmi"]


def _ports_meet(p: gf.Port, q: gf.Port) -> bool:
    """Whether `p` and `q` coincide on the grid and face each other."""
    return (
        _coincide(p, q) and abs((p.orientation - q.orientation) % 360.0 - 180.0) < 1e-6
    )


def _stage_input(previous: gf.Instance) -> gf.Component:
    """Port-only splitter stub matching `previous`'s actual outputs."""
    top = previous["o3"]
    bot = previous["o4"]
    stub = gf.Component("mzi_lattice_input")
    stub.add_port("o3", port=top.moved(-top.x, 0.0))
    stub.add_port("o4", port=bot.moved(-top.x, 0.0))
    return stub


def mzi_lattice(
    coupler_lengths: Sequence[float] = (10.0, 20.0),
    coupler_gaps: Sequence[float] = (0.2, 0.3),
    delta_lengths: Sequence[float] = (10.0,),
    mzi: str = "mzi_coupler",
    splitter: gt.ComponentSpecOrComponent = "coupler",
) -> gf.Component:
    """Mzi lattice filter.

    Args:
        coupler_lengths: list of length for each coupler.
        coupler_gaps: list of coupler gaps.
        delta_lengths: list of length differences.
        mzi: function for the mzi.
        splitter: splitter function.

    Keyword Args:
        length_y: vertical length for both and top arms.
        length_x: horizontal length.
        bend: 90 degrees bend library.
        straight: straight function.
        straight_y: straight for length_y and delta_length.
        straight_x_top: top straight for length_x.
        straight_x_bot: bottom straight for length_x.
        cross_section: for routing (sxtop/sxbot to combiner).

    ```text
               ______             ______
              |      |           |      |
              |      |           |      |
         cp1==|      |===cp2=====|      |=== .... ===cp_last===
              |      |           |      |
              |      |           |      |
             DL1     |          DL2     |
              |      |           |      |
              |______|           |      |
                                 |______|
    ```

    Notes:
        A lattice of `mzi`s: `coupler_lengths`/`coupler_gaps` per `splitter`,
        `delta_lengths` per stage. gdsfactory9's `mzi` spec is resolved and called with
        its own arguments (gdsfactory9's alias names, e.g. `mzi_coupler`, are the
        default).
    """
    if len(coupler_lengths) != len(coupler_gaps):
        raise ValueError("coupler_lengths and coupler_gaps must be the same length")
    if len(coupler_lengths) != len(delta_lengths) + 1:
        raise ValueError("coupler_lengths must be one longer than delta_lengths")
    c = gf.Component("mzi_lattice")

    def stage(
        splitter: gt.ComponentSpecOrComponent,
        combiner: gt.ComponentSpecOrComponent,
        with_splitter: bool,
        delta_length: float,
    ) -> gf.Component:
        return gf.get_component(
            mzi,
            splitter=splitter,
            combiner=combiner,
            with_splitter=with_splitter,
            delta_length=delta_length,
        )

    coupler = gf.get_cell(splitter)
    cp1 = coupler(gap=coupler_gaps[0], length=coupler_lengths[0])
    combiner = coupler(gap=coupler_gaps[1], length=coupler_lengths[1])
    sfirst = sprevious = c << stage(cp1, combiner, True, delta_lengths[0])
    for length, gap, delta_length in zip(
        coupler_lengths[2:], coupler_gaps[2:], delta_lengths[1:]
    ):
        stage_input = _stage_input(sprevious)
        combiner = coupler(length=length, gap=gap)
        s = c << stage(stage_input, combiner, False, delta_length)
        # Without a splitter, o1 is the upper arm and o2 the lower.
        s.connect("o1", sprevious["o3"])
        if not _ports_meet(s["o2"], sprevious["o4"]):
            raise ValueError(
                "mzi_lattice stage lower arm does not meet previous stage output: "
                f"stage o2={s['o2'].center} ({s['o2'].orientation} deg) vs "
                f"previous o4={sprevious['o4'].center} ({sprevious['o4'].orientation} deg)"
            )
        s.connect("o2", sprevious["o4"])
        sprevious = s
    ports = [p for p in sfirst.ports if abs(p.orientation - 180.0) < 1e-6]
    ports += [p for p in sprevious.ports if abs(p.orientation) < 1e-6]
    add_numbered_ports(c, ports)
    return c


def mzi_lattice_mmi(
    coupler_widths: tuple[float | None, float | None] = (0.0, 0.0),
    coupler_widths_tapers: tuple[float, ...] = (1.0, 1.0),
    coupler_lengths_tapers: tuple[float, ...] = (10.0, 10.0),
    coupler_lengths_mmis: tuple[float, ...] = (5.5, 5.5),
    coupler_widths_mmis: tuple[float, ...] = (2.5, 2.5),
    coupler_gaps_mmis: tuple[float, ...] = (0.25, 0.25),
    taper_functions_mmis: tuple[str, ...] = ("taper", "taper"),
    straight_functions_mmis: tuple[str, ...] = ("straight", "straight"),
    cross_sections_mmis: tuple[str, ...] = ("strip", "strip"),
    delta_lengths: tuple[float, ...] = (10.0,),
    mzi: str = "mzi2x2_2x2",
    splitter: gt.ComponentSpecOrComponent = "mmi2x2",
) -> gf.Component:
    """Mzi lattice filter, with MMI couplers.

    Args:
        coupler_widths: (for each MMI coupler, list of) input and output straight width.
        coupler_widths_tapers: (for each MMI coupler, list of) interface between input straights and mmi region.
        coupler_lengths_tapers: (for each MMI coupler, list of) into the mmi region.
        coupler_lengths_mmis: (for each MMI coupler, list of) in x direction.
        coupler_widths_mmis: (for each MMI coupler, list of) in y direction.
        coupler_gaps_mmis: (for each MMI coupler, list of) (width_taper + gap between tapered wg)/2.
        taper_functions_mmis: (for each MMI coupler, list of) taper function.
        straight_functions_mmis: (for each MMI coupler, list of) straight function.
        cross_sections_mmis: (for each MMI coupler, list of) spec.
        delta_lengths: list of length differences.
        mzi: function for the mzi.
        splitter: splitter function.

    Keyword Args:
        length_y: vertical length for both and top arms.
        length_x: horizontal length.
        bend: 90 degrees bend library.
        straight: straight function.
        straight_y: straight for length_y and delta_length.
        straight_x_top: top straight for length_x.
        straight_x_bot: bottom straight for length_x.
        cross_section: for routing (sxtop/sxbot to combiner).

    ```text
               ______             ______
              |      |           |      |
              |      |           |      |
         cp1==|      |===cp2=====|      |=== .... ===cp_last===
              |      |           |      |
              |      |           |      |
             DL1     |          DL2     |
              |      |           |      |
              |______|           |      |
                                 |______|
    ```

    Notes:
        A lattice of `mzi`s with MMI couplers: each coupler's `width`,
        `width_taper`, `length_taper`, `length_mmi`, `width_mmi`, `gap_mmi`,
        `taper`, `straight` and `cross_section` per position, and `delta_lengths`
        per stage. gdsfactory9 takes the mzi and the splitter as specs; here both are
        resolved through `get_component`, and gdsfactory9's `mzi` alias name
        (`mzi2x2_2x2`) is the default. A coupler width of 0 means the
        cross-section's.
    """
    length = len(coupler_widths)
    per_mmi = (
        coupler_widths_tapers,
        coupler_lengths_tapers,
        coupler_lengths_mmis,
        coupler_widths_mmis,
        coupler_gaps_mmis,
        taper_functions_mmis,
        straight_functions_mmis,
        cross_sections_mmis,
    )
    if any(len(spec) != length for spec in per_mmi):
        raise ValueError("all MMI-related argument lists must be the same length")
    if len(coupler_widths) != len(delta_lengths) + 1:
        raise ValueError("coupler_widths must be one longer than delta_lengths")
    c = gf.Component("mzi_lattice_mmi")

    def mmi(index: int) -> gf.Component:
        return gf.get_component(
            splitter,
            width=coupler_widths[index],
            width_taper=coupler_widths_tapers[index],
            length_taper=coupler_lengths_tapers[index],
            length_mmi=coupler_lengths_mmis[index],
            width_mmi=coupler_widths_mmis[index],
            gap_mmi=coupler_gaps_mmis[index],
            taper=taper_functions_mmis[index],
            straight=straight_functions_mmis[index],
            cross_section=cross_sections_mmis[index],
        )

    def stage(
        splitter_component: gt.ComponentSpecOrComponent,
        combiner: gt.ComponentSpecOrComponent,
        with_splitter: bool,
        delta_length: float,
    ) -> gf.Component:
        return gf.get_component(
            mzi,
            splitter=splitter_component,
            combiner=combiner,
            with_splitter=with_splitter,
            delta_length=delta_length,
        )

    cp1 = mmi(0)
    sfirst = sprevious = c << stage(cp1, mmi(1), True, delta_lengths[0])
    stages = [
        c << stage(mmi(1), mmi(index), False, delta_lengths[index - 1])
        for index in range(2, length)
    ]
    for s in stages:
        s.connect("o1", sprevious["o4"])
        sprevious = s
    ports = [p for p in sfirst.ports if abs(p.orientation - 180.0) < 1e-6]
    ports += [p for p in sprevious.ports if abs(p.orientation) < 1e-6]
    add_clockwise(c, ports)
    return c
