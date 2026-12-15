from __future__ import annotations


import pytest
from pytest_regressions.data_regression import DataRegressionFixture

import gdsfactory as gf


@pytest.mark.accepted_divergence(
    "with no backbone each pair turns through two bends; gdsfactory10 sets the first "
    "corner one bend tangent (for the actual turn) ahead of the port, while "
    "kfactory's `optimize_route` sizes that first bend for the supplementary "
    "angle (180 - turn) and so turns ~19 um out: gdsfactory10's routes are 78/80 um "
    "against gdsfactory's 84/86 um, both reaching the ports on their axis"
)
def test_route_bundle_all_angle(
    data_regression: DataRegressionFixture, check: bool = True
) -> None:
    c = gf.Component()

    mmi = gf.components.mmi2x2(width_mmi=10, gap_mmi=3)
    mmi1 = c << mmi
    mmi2 = c << mmi

    mmi2.dmove((100, 10))
    mmi2.rotate(30)

    routes = gf.routing.route_bundle_all_angle(
        c,
        mmi1.ports.filter(orientation=0),
        [mmi2.ports["o2"], mmi2.ports["o1"]],
    )
    if check:
        lengths = {i: int(route.length) for i, route in enumerate(routes)}
        data_regression.check(lengths)
