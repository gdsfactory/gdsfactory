from __future__ import annotations

import pytest

A_METAL_PROFILE_HAS_NO_BEND = (
    "gdsfactory10's `CrossSection`/`Port` carry no electrical kind, so a "
    "metal or multi-section profile's ports are `optical` and the route "
    "defaults to `bend_euler`; gdsfactory picks the profile's bend "
    "(`wire_corner`/`wire_corner_sections`) — a profile-model re-model"
)
import gdsfactory as gf
from pytest_regressions.data_regression import DataRegressionFixture


@pytest.mark.accepted_divergence(
    "gdsfactory10's `Route.length` sums the placed cells' recorded lengths, "
    "while gdsfactory's `ManhattanRoute.length` carries the exact spine "
    "lengths (sub-dbu): the two differ by <1 dbu per route (a routing "
    "precision divergence)"
)
def test_route_south(
    data_regression: DataRegressionFixture, check: bool = True
) -> None:
    c = gf.Component()
    cr = c << gf.components.mmi2x2()
    routes = gf.routing.route_south(c, cr)

    lengths: dict[int, float] = {}
    for i, route in enumerate(routes):
        lengths[i] = route.length
    if check:
        data_regression.check(lengths)
