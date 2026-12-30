"""`gdsfactory.routing`: planners and routers.

For new routes, use `gf.plan` to plan port pairs without placing geometry,
then call your materializer directly: `mat(c, spines)`.

**Legacy · gdsfactory9** marks supported routers such as `gf.routing.route_single`
that combine planning and placement. The label indicates compatibility, not
deprecation. The planners in `gf.routing.plan` and helpers such as
`gf.routing.route_spine` (points) and `gf.routing.path_L` (a `Path` with
`.points`) also remain available.

The submodule is split into one file per router family:

- `route_manhattan` — kfactory's `place_manhattan` backbone (gdsfactory10's own name),
- `route_single` — `route_single`, `route_single_electrical`,
- `route_bundle` — `route_bundle`, `route_bundle_electrical`,
- `route_loopback` — `route_loopback` (gdsfactory10's own name),
- `route_quad` — `route_quad`,
- `fanout2x2` — `fanout2x2`,
- `route_ports_to_side` — `route_ports_to_side`,
- `route_fiber_array` / `add_fiber_array` / `add_fiber_single` — the fiber
  arrays,
- `add_edge_couplers` — edge couplers on the facets (gdsfactory10's own name),
- `add_fiber_array_group` — one fiber array for several components
  (gdsfactory10's own name),
- `_smart`, `_trans` — the internal placement helpers.

Each implemented router that mirrors a gdsfactory9 one carries
`@gdsfactory._migration.mirrors`, so a gdsfactory9 keyword it does
not honor warns instead of being swallowed.
"""

from __future__ import annotations

from gdsfactory._routes import route_spine
from gdsfactory.kf import LoopPosition, LoopSide, PathLengthConfig

from . import plan, sort_ports, utils
from .add_edge_couplers import add_edge_couplers
from .add_electrical_pads_shortest import add_electrical_pads_shortest
from .add_electrical_pads_top import add_electrical_pads_top
from .add_electrical_pads_top_dc import add_electrical_pads_top_dc
from .add_fiber_array import add_fiber_array
from .add_fiber_array_group import add_fiber_array_group
from .add_fiber_single import add_fiber_single
from .add_pads import add_pads_bot, add_pads_top
from .fanout2x2 import fanout2x2
from .resolve_pins import resolve_pin_pair, resolve_pins
from .route_astar import route_astar, route_astar_waypoints
from .route_bundle import (
    route_bundle,
    route_bundle_electrical,
    route_bundle_from_waypoints,
)
from .route_bundle_all_angle import route_bundle_all_angle
from .route_bundle_sbend import route_bundle_sbend
from .route_dubins import dubins_path, route_dubins
from .route_fiber_array import route_fiber_array
from .route_loopback import route_loopback
from .route_manhattan import route_manhattan
from .route_ports_to_side import route_ports_to_side, route_ports_to_x, route_ports_to_y
from .route_quad import route_quad
from .route_sharp import (
    path_C,
    path_J,
    path_L,
    path_manhattan,
    path_straight,
    path_U,
    path_V,
    path_Z,
    route_sharp,
)
from .route_single import route_single, route_single_electrical
from .route_single_sbend import route_single_sbend
from .route_south import route_south

__all__ = [
    "LoopPosition",
    "LoopSide",
    "PathLengthConfig",
    "add_edge_couplers",
    "add_electrical_pads_shortest",
    "add_electrical_pads_top",
    "add_electrical_pads_top_dc",
    "add_fiber_array",
    "add_fiber_array_group",
    "add_fiber_single",
    "add_pads_bot",
    "add_pads_top",
    "dubins_path",
    "fanout2x2",
    "path_C",
    "path_J",
    "path_L",
    "path_U",
    "path_V",
    "path_Z",
    "path_manhattan",
    "path_straight",
    "plan",
    "resolve_pin_pair",
    "resolve_pins",
    "route_astar",
    "route_astar_waypoints",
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
    "route_spine",
    "sort_ports",
    "utils",
]
