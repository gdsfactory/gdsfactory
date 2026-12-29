"""Rule-based materializer passes and helpers for turning spines into geometry.

Use these passes inside a ``@gf.materializer`` recipe:

    @gf.materializer(domain="optical", bend=10)
    def waveguide(c, spines):
        turn = gf.components.bend_euler(radius=10)
        runs = gf.materialize.place_bends_at_corners(c, spines, turn)
        return gf.materialize.place_straights(c, runs, gf.components.straight)

Use ``gf.materialize.measure_bend(cell)`` to read a 90° bend's ``(entry, exit)``
footprint from its ports without hardcoding dimensions.
"""

from __future__ import annotations

from gdsfactory._materializers import (
    Route,
    Spine,
    UnplacedError,
    bends_and_straights,
    chain,
    link,
    measure_bend,
    place,
    place_all,
    place_bends,
    place_bends_at_corners,
    place_crossings,
    place_extrude,
    place_sbends,
    place_straights,
    place_taper_polygon,
    place_tapers,
    plot_spines,
    require_placed,
    run_atomic,
)

__all__ = [
    "Route",
    "Spine",
    "UnplacedError",
    "bends_and_straights",
    "chain",
    "link",
    "measure_bend",
    "place",
    "place_all",
    "place_bends",
    "place_bends_at_corners",
    "place_crossings",
    "place_extrude",
    "place_sbends",
    "place_straights",
    "place_taper_polygon",
    "place_tapers",
    "plot_spines",
    "require_placed",
    "run_atomic",
]
