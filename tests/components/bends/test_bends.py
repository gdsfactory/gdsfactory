from __future__ import annotations

import warnings

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.components.bends.bend_circular import bend_circular
from gdsfactory.components.bends.bend_circular_heater import bend_circular_heater
from gdsfactory.components.bends.bend_modified_hermite import bend_modified_hermite180
from gdsfactory.components.bends.bend_topic import bend_topic
from gdsfactory.typings import LayerSpec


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


@pytest.mark.parametrize(
    "bend",
    [
        "bend_topic",
        "bend_topic180",
        "bend_topic_s",
        "bend_topic_all_angle",
        "bend_s_offset",
    ],
)
@pytest.mark.parametrize("width", [0.5, 1.0])
def test_bend_width_keeps_auxiliary_bands(bend: str, width: float) -> None:
    c = gf.get_component(bend, width=width, cross_section="rib")
    assert [port.width for port in c.ports] == [width, width]
    assert set(c.get_polygons()) == {(1, 0), (3, 0)}


@pytest.mark.parametrize(
    "bend", ["bend_topic", "bend_topic180", "bend_topic_s", "bend_topic_all_angle"]
)
@pytest.mark.parametrize(
    ("layer", "expected_layer"),
    [((2, 0), (2, 0)), ((0, 0), (0, 0)), (0, (0, 0))],
)
@pytest.mark.parametrize(("width", "expected"), [(0.0, 0.5), (1.0, 1.0)])
def test_bend_topic_layer(
    bend: str,
    layer: LayerSpec | int,
    expected_layer: tuple[int, int],
    width: float,
    expected: float,
) -> None:
    c = gf.get_component(bend, layer=layer, width=width, cross_section="rib")
    assert [port.width for port in c.ports] == [expected, expected]
    assert set(c.get_polygons()) == {expected_layer}


@pytest.mark.parametrize("layer", ["", None, (2, 0), 0])
@pytest.mark.parametrize(
    ("width", "match"),
    [(0.0001, "non-positive"), (-0.5, "positive")],
)
def test_bend_topic_invalid_width(
    layer: LayerSpec | int | None, width: float, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        gf.get_component("bend_topic", layer=layer, width=width)


@pytest.mark.parametrize("width", [0.5005, 0.501])
def test_bend_topic_width_snapping_consistent_with_layer(width: float) -> None:
    base = gf.get_component("bend_topic", width=width)
    with_layer = gf.get_component("bend_topic", width=width, layer=(2, 0))
    with_layer_zero = gf.get_component("bend_topic", width=width, layer=0)
    assert [p.width for p in with_layer.ports] == [p.width for p in base.ports]
    assert [p.width for p in with_layer_zero.ports] == [p.width for p in base.ports]
    assert set(with_layer.get_polygons()) == {(2, 0)}
    assert set(with_layer_zero.get_polygons()) == {(0, 0)}


@pytest.mark.parametrize("layer", ["", None])
def test_bend_topic_unset_layer_keeps_auxiliary_bands(layer: LayerSpec | None) -> None:
    c = gf.get_component("bend_topic", layer=layer, width=1.0, cross_section="rib")
    assert [port.width for port in c.ports] == [1.0, 1.0]
    assert set(c.get_polygons()) == {(1, 0), (3, 0)}


@pytest.mark.parametrize(("layer", "width"), [("", 1.0), ((2, 0), 0.0)])
def test_bend_topic_override_keeps_radius_min(layer: LayerSpec, width: float) -> None:
    with pytest.raises(ValueError, match="radius_min"):
        bend_topic(radius=1, layer=layer, width=width)
    c = bend_topic(radius=1, layer=layer, width=width, allow_min_radius_violation=True)
    assert c.info["radius"] == 1


def test_bend_modified_hermite180() -> None:
    c = bend_modified_hermite180(radius=15, width1=0.6, width2=0.4)
    assert np.isclose(c["o1"].width, 0.6)
    assert np.isclose(c["o2"].width, 0.4)
    assert c["o1"].angle == c["o2"].angle
