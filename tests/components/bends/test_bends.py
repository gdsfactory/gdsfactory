from __future__ import annotations

import warnings

import numpy as np
import pytest
from gdsfactory.components.bends.bend_circular import bend_circular
from gdsfactory.components.bends.bend_circular_heater import bend_circular_heater
from gdsfactory.components.bends.bend_modified_hermite import bend_modified_hermite180
from gdsfactory.components.bends.bend_topic import bend_topic


def test_bend_circular_heater_min_radius() -> None:
    with pytest.raises(ValueError, match="min_bend_radius 1"):
        bend_circular_heater(radius=1, allow_min_radius_violation=False)


@pytest.mark.parametrize("angle", [-90, -180])
def test_bend_circular_negative_standard_angle_does_not_warn(angle: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bend_circular(radius=10, angle=angle)


def test_bend_topic_allow_min_radius_violation() -> None:
    with pytest.raises(ValueError):
        bend_topic(radius=1, allow_min_radius_violation=False)

    c = bend_topic(radius=1, allow_min_radius_violation=True)
    assert c.info["radius"] == 1
    assert len(c.ports) == 2


def test_bend_topic_negative_angle_mirrors_positive() -> None:
    left = bend_topic(radius=10, angle=90)
    right = bend_topic(radius=10, angle=-90)
    (xmin, ymin), (xmax, ymax) = left.bbox()
    assert right.bbox() == ((xmin, -ymax), (xmax, -ymin))
    assert (right["o1"].x, right["o1"].y, right["o1"].angle) == (0, 0, 180)
    assert (right["o2"].x, right["o2"].y, right["o2"].angle) == (10, -10, 270)


def test_bend_modified_hermite180() -> None:
    c = bend_modified_hermite180(radius=15, width1=0.6, width2=0.4)
    assert np.isclose(c["o1"].width, 0.6)
    assert np.isclose(c["o2"].width, 0.4)
    assert c["o1"].angle == c["o2"].angle
