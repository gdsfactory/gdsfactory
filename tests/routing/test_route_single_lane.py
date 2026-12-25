"""`route_single` leaves the plain Manhattan path only to not cross itself."""

import gdsfactory as gf
import numpy as np
import pytest


def _points(
    end: tuple[float, float, float], start_straight_length: float = 0
) -> list[list[float]]:
    c = gf.Component()
    route = gf.routing.route_single(
        c,
        (0, 0, 0),
        end,
        cross_section="strip",
        start_straight_length=start_straight_length,
    )
    return route.points.tolist()


def test_a_start_straight_does_not_make_the_route_cross_itself() -> None:
    assert _points((0, 10, 0), start_straight_length=20) == [
        [0, 0],
        [30, 0],
        [30, -20],
        [50, -20],
        [50, 10],
        [0, 10],
    ]


@pytest.mark.parametrize(
    "end", [(10, -10, 90), (10, 15, 0), (50, 5, 180), (-100, 200, 0)]
)
def test_other_routes_keep_the_plain_path(end: tuple[float, float, float]) -> None:
    np.testing.assert_array_equal(
        _points(end), gf.routing.route_manhattan((0, 0, 0), end, 10)
    )
