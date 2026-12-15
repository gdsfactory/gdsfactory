"""`gdsfactory.routing`: the gdsfactory9 routers as a spine plus a materializer.

A router is two things: an **algorithm** that turns ports into
a sharp-corner **backbone** (a polyline), and the **materialization** of that
backbone through `gdsfactory.route`. Every router here computes a
backbone and hands it to the materializer; none places geometry of its own.

The submodule mirrors `gf.routing`'s names so a demo cell ports nearly
verbatim. It is split into one file per router family, under gdsfactory9's
names:

- `route_manhattan` — kfactory's `place_manhattan` backbone (gdsfactory10's own name),
- `route_single` — `route_single`, `route_single_electrical`,
- `route_bundle` — `route_bundle`, `route_bundle_electrical`,
- `route_loopback` — `route_loopback` (gdsfactory10's own name),
- `route_quad` — `route_quad`,
- `fanout2x2` — `fanout2x2`,
- `route_ports_to_side` — `route_ports_to_side`,
- `route_fiber_array` / `add_fiber_array` / `add_fiber_single` — the fiber
  arrays,
- `_smart`, `_trans` — the internal placement helpers.

Each implemented router that mirrors a gdsfactory9 one carries
`@gdsfactory._migration.mirrors`, so a gdsfactory9 keyword it does
not honor warns instead of being swallowed.

Deferred: the all-angle, sbend, astar, dubins and sharp
routers; they raise rather than place an approximation. Drafted in Python over the `gdsf-types` rule and the materializer;
it moves to `gdsf-sdk` when it stabilizes.

"""

from __future__ import annotations

from gdsfactory.kf import LoopPosition, LoopSide, PathLengthConfig

from . import sort_ports, utils
from .add_electrical_pads_shortest import add_electrical_pads_shortest
from .add_electrical_pads_top import add_electrical_pads_top
from .add_electrical_pads_top_dc import add_electrical_pads_top_dc
from .add_fiber_array import add_fiber_array
from .add_fiber_single import add_fiber_single
from .add_pads import add_pads_bot, add_pads_top
from .fanout2x2 import fanout2x2
from .resolve_pins import resolve_pin_pair, resolve_pins
from .route_astar import route_astar
from .route_bundle import (
    route_bundle,
    route_bundle_electrical,
    route_bundle_from_waypoints,
)
from .route_bundle_all_angle import route_bundle_all_angle
from .route_bundle_sbend import route_bundle_sbend
from .route_dubins import route_dubins
from .route_fiber_array import route_fiber_array
from .route_loopback import route_loopback
from .route_manhattan import route_manhattan
from .route_ports_to_side import route_ports_to_side, route_ports_to_x, route_ports_to_y
from .route_quad import route_quad
from .route_sharp import route_sharp
from .route_single import route_single, route_single_electrical
from .route_single_sbend import route_single_sbend
from .route_south import route_south

__all__ = [
    "LoopPosition",
    "LoopSide",
    "PathLengthConfig",
    "add_electrical_pads_shortest",
    "add_electrical_pads_top",
    "add_electrical_pads_top_dc",
    "add_fiber_array",
    "add_fiber_single",
    "add_pads_bot",
    "add_pads_top",
    "fanout2x2",
    "resolve_pin_pair",
    "resolve_pins",
    "route_astar",
    "route_bundle",
    "route_bundle_all_angle",
    "route_bundle_electrical",
    "route_bundle_from_waypoints",
    "route_bundle_sbend",
    "route_dubins",
    "route_fiber_array",
    "route_loopback",
    "route_manhattan",
    "route_ports_to_side",
    "route_ports_to_x",
    "route_ports_to_y",
    "route_quad",
    "route_sharp",
    "route_single",
    "route_single_electrical",
    "route_single_sbend",
    "route_south",
    "sort_ports",
    "utils",
]
