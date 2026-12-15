"""The demo's declared routing materializers.

Each is a plain function `(c, spines, **config)` that writes into `c` over a
work-list of spines and **returns the leftovers**: the body *is* the
implementation, a pure pass. It never calls `place`/`place_all` — the terminal
"this route must be complete" decision belongs to the caller (the route driver
uses the checked face).



"""

from typing import Any

import gdsfactory as gf

from demo.bends import bend_euler, bend_s
from demo.tapers import taper_cross_section
from demo.waveguides import straight


@gf.materializer(domain="optical")
def bend_and_straight(
    c: gf.Component,
    spines: list[gf.Spine],
    radius: float = 10.0,
    route_spacing: float = 3.0,
) -> list[gf.Spine]:
    """Place floorplan bends and straights: a starting point to edit."""
    from functools import partial

    from gdsfactory._materializers import place_bends_at_corners, place_straights

    leftover = []
    for spine in spines:
        xs = spine.start.cross_section
        # Both handed bends, so the placer never reflects: a symmetric profile
        # cannot tell, an asymmetric one keeps its bands on one side.
        runs = place_bends_at_corners(
            c,
            spine,
            bend_euler(radius=radius, angle=90.0, cross_section=xs),
            bend_euler(radius=radius, angle=-90.0, cross_section=xs),
        )
        leftover.extend(place_straights(c, runs, partial(straight, cross_section=xs)))
    return leftover


@gf.materializer(domain="optical")
def smooth(
    c: gf.Component,
    spines: list[gf.Spine],
    radius: float = 10.0,
    taper_slope: float = 0.1,
    max_sbend: Any = None,
) -> list[gf.Spine]:
    """S-bends, bends, real tapers and straights, composed from the SDK passes.

    A step that cannot fit two bends (shorter than `max_sbend`, by default
    `2 * radius`) becomes one S-bend cell, a corner a `bend_euler`, a width
    change a bounded taper, the rest a straight. The order is the
    constrained-first rule: S-bends and bends decide where the straights start
    and stop. The cells are built per spine from its start
    cross-section, so the route keeps its own profile.
    """
    from gdsfactory._materializers import (
        chain,
        place_bends_at_corners,
        place_sbends,
        place_straights,
        place_tapers,
    )

    max_offset = 2.0 * radius if max_sbend is None else max_sbend

    def transition(
        start_xs: gf.CrossSection,
        end_xs: gf.CrossSection,
    ) -> gf.Component:
        length = max(abs(end_xs.width - start_xs.width) / taper_slope, 1.0)
        return taper_cross_section(
            cross_section1=start_xs,
            cross_section2=end_xs,
            length=length,
        )

    leftover = []
    for spine in spines:
        xs = spine.start.cross_section

        def sbend(offset: float, xs: gf.CrossSection = xs) -> gf.Component:
            length = max(4.0 * abs(offset), 10.0)
            return bend_s(size=(length, offset), cross_section=xs)

        composed = chain(
            lambda component, work, sbend=sbend: place_sbends(
                component, work, sbend, max_offset=max_offset
            ),
            lambda component, work, xs=xs: place_bends_at_corners(
                component,
                work,
                bend_euler(radius=radius, angle=90.0, cross_section=xs),
                bend_euler(radius=radius, angle=-90.0, cross_section=xs),
            ),
            lambda component, work: place_tapers(component, work, transition),
            # `place_straights` passes each span's own cross-section.
            lambda component, work: place_straights(component, work, straight),
        )
        leftover.extend(composed(c, [spine]))
    return leftover


@gf.materializer(domain="electrical")
def polygon(
    c: gf.Component, spines: list[gf.Spine], taper_slope: float = 0.2
) -> list[gf.Spine]:
    """Sweep the route's profile as polygons; a width change is a real taper.

    The electrical counterpart of `bend_and_straight`. A uniform span is swept
    with `extrude`; a width change is a **bounded** taper (a slope rule), not
    the built-in's neck to the narrowest core; a corner comes
    for free from the sweep, and the pieces are unioned.


    """
    from gdsfactory._materializers import chain, place_extrude, place_taper_polygon

    def taper(
        start_xs: gf.CrossSection,
        end_xs: gf.CrossSection,
    ) -> float:
        return max(abs(end_xs.width - start_xs.width) / taper_slope, 1.0)

    composed = chain(
        lambda component, work: place_taper_polygon(component, work, taper),
        place_extrude,
    )
    leftover = composed(c, spines)
    # Union is the materializer's call: weld the
    # swept pieces into one region per layer, as the built-in did.
    c.flatten(merge=True)
    return leftover
