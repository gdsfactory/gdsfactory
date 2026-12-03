import warnings

import numpy as np
import pytest

import gdsfactory as gf
from gdsfactory.components.bends.bend_circular import (
    bend_circular,
    bend_circular_all_angle,
)
from gdsfactory.components.bends.bend_circular_heater import bend_circular_heater
from gdsfactory.components.bends.bend_euler import bend_euler, bend_euler_all_angle
from gdsfactory.components.bends.bend_modified_hermite import (
    bend_modified_hermite,
    bend_modified_hermite180,
    bend_modified_hermite_all_angle,
    bend_modified_hermite_s,
)
from gdsfactory.components.bends.bend_s import bend_s, get_min_sbend_size
from gdsfactory.components.bends.bend_topic import bend_topic, bend_topic_all_angle
from gdsfactory.cross_section.utils import cross_section

# Alternate processes use dedicated layers, not the generic PDK's slab layers.


def test_bend_circular_heater_min_radius() -> None:
    with pytest.raises(ValueError, match="min_bend_radius 1"):
        bend_circular_heater(radius=1, allow_min_radius_violation=False)


def test_bend_circular_heater_valid_radius() -> None:
    c = bend_circular_heater(radius=10, angle=90, allow_min_radius_violation=False)
    assert c.info["dy"] == 10
    assert c.info["dy"] == 10
    assert len(c.ports) == 2


def test_bend_circular_heater() -> None:
    c = bend_circular_heater(radius=10, angle=90, allow_min_radius_violation=True)
    assert c.info["dy"] == 10
    assert c.info["dy"] == 10
    assert len(c.ports) == 2


def test_bend_circular() -> None:
    c = bend_circular(radius=10, angle=90)
    assert c.info["length"] > 0
    assert c.info["radius"] == 10
    assert c.info["width"] > 0
    assert c.info["dy"] > 0
    assert len(c.ports) == 2

    with pytest.warns(UserWarning):
        _ = bend_circular(radius=10, angle=45)

    with pytest.raises(ValueError):
        bend_circular(radius=1, allow_min_radius_violation=False)

    ca = bend_circular_all_angle(radius=10, angle=45)
    assert isinstance(ca, gf.ComponentAllAngle)


@pytest.mark.parametrize("angle", [-90, -180])
def test_bend_circular_negative_standard_angle_does_not_warn(angle: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bend_circular(radius=10, angle=angle)


def test_bend_circular_layer_width() -> None:
    c1 = bend_circular(radius=10, layer=(902, 0), width=0.6)
    assert c1.info["width"] == 0.6
    assert (902, 0) in c1.layers

    c2 = bend_circular(radius=10, layer=(903, 0))
    assert (903, 0) in c2.layers

    c3 = bend_circular(radius=10, width=0.8)
    assert c3.info["width"] == 0.8

    c4 = bend_circular(radius=10)
    assert c4.info["width"] > 0
    assert len(c4.layers) > 0


def test_bend_circular_allow_min_radius_violation() -> None:
    with pytest.raises(ValueError):
        bend_circular(radius=1, allow_min_radius_violation=False)

    c = bend_circular(radius=1, allow_min_radius_violation=True)
    assert c.info["radius"] == 1
    assert len(c.ports) == 2

    c = bend_circular(radius=1, allow_min_radius_violation=True)
    assert c.info["radius"] == 1
    assert len(c.ports) == 2


def test_bend_euler() -> None:
    c1 = bend_euler(radius=10, angle=90)
    assert isinstance(c1, gf.Component)
    assert not isinstance(c1, gf.ComponentAllAngle)

    c2 = bend_euler_all_angle(radius=10, angle=90)
    assert isinstance(c2, gf.ComponentAllAngle)

    c3 = bend_euler(radius=10, layer=(902, 0), width=0.5)
    assert isinstance(c3, gf.Component)
    assert c3.info["width"] == 0.5
    assert (902, 0) in c3.layers

    c4 = bend_euler(radius=10, layer=(903, 0))
    assert isinstance(c4, gf.Component)
    assert (903, 0) in c4.layers

    c5 = bend_euler(radius=10, width=0.8)
    assert isinstance(c5, gf.Component)
    assert c5.info["width"] == 0.8

    c6 = bend_euler(radius=10)
    assert isinstance(c6, gf.Component)
    assert c6.info["width"] > 0
    assert len(c6.layers) > 0


def test_bend_topic() -> None:
    c1 = bend_topic(radius=10, angle=90)
    assert isinstance(c1, gf.Component)
    assert not isinstance(c1, gf.ComponentAllAngle)

    c2 = bend_topic_all_angle(radius=10, angle=90)
    assert isinstance(c2, gf.ComponentAllAngle)

    c3 = bend_topic(radius=10, layer=(902, 0), width=0.5)
    assert isinstance(c3, gf.Component)
    assert c3.info["width"] == 0.5
    assert (902, 0) in c3.layers

    c4 = bend_topic(radius=10, layer=(903, 0))
    assert isinstance(c4, gf.Component)
    assert (903, 0) in c4.layers

    c5 = bend_topic(radius=10, width=0.8)
    assert isinstance(c5, gf.Component)
    assert c5.info["width"] == 0.8

    c6 = bend_topic(radius=10)
    assert isinstance(c6, gf.Component)
    assert c6.info["width"] > 0
    assert len(c6.layers) > 0


def test_bend_euler_allow_min_radius_violation() -> None:
    with pytest.raises(ValueError):
        bend_euler(radius=1, allow_min_radius_violation=False)

    c = bend_euler(radius=1, allow_min_radius_violation=True)
    assert c.info["radius"] == 1
    assert len(c.ports) == 2


def test_bend_topic_allow_min_radius_violation() -> None:
    with pytest.raises(ValueError):
        bend_topic(radius=1, allow_min_radius_violation=False)

    c = bend_topic(radius=1, allow_min_radius_violation=True)
    assert c.info["radius"] == 1
    assert len(c.ports) == 2


def test_bezier_curve() -> None:
    import numpy as np

    from gdsfactory.components.bends.bend_s import bezier_curve

    t = np.linspace(0, 1, 10)
    control_points = ((0, 0), (5, 0), (5, 2), (10, 2))
    points = bezier_curve(t, control_points)
    assert isinstance(points, np.ndarray)
    assert points.shape == (10, 2)
    assert np.allclose(points[0], (0, 0))
    assert np.allclose(points[-1], (10, 2))


def test_bezier() -> None:
    c = gf.components.bezier()
    assert isinstance(c, gf.Component)
    assert len(c.ports) == 2
    assert "length" in c.info
    assert "min_bend_radius" in c.info
    assert "start_angle" in c.info
    assert "end_angle" in c.info

    c2 = gf.components.bezier(
        control_points=((0, 0), (5, 0), (5, 2), (10, 2)),
        npoints=101,
        with_manhattan_facing_angles=False,
        start_angle=0,
        end_angle=0,
        cross_section="strip",
    )
    assert isinstance(c2, gf.Component)
    assert len(c2.ports) == 2


def test_find_min_curv_bezier_control_points() -> None:
    from gdsfactory.components.bends.bend_s import find_min_curv_bezier_control_points

    points = find_min_curv_bezier_control_points(
        start_point=(0, 0),
        end_point=(10, 5),
        start_angle=0,
        end_angle=45,
        npoints=101,
        alpha=0.05,
        nb_pts=2,
    )
    assert isinstance(points, tuple)
    assert len(points) == 4
    assert all(isinstance(p, tuple) and len(p) == 2 for p in points)


def test_bend_s() -> None:
    c = bend_s()
    assert isinstance(c, gf.Component)
    assert len(c.ports) == 2
    assert "length" in c.info
    assert "min_bend_radius" in c.info

    c2 = bend_s(size=(10, 0))
    assert isinstance(c2, gf.Component)
    assert len(c2.ports) == 2
    assert c2.info["length"] == 10

    c3 = bend_s(
        size=(15, 5),
        npoints=150,
        cross_section="strip",
        allow_min_radius_violation=True,
    )
    assert isinstance(c3, gf.Component)
    assert len(c3.ports) == 2


def test_bend_s_width_overrides_cross_section_width() -> None:
    cross_section = gf.cross_section.strip(width=0.5, layer=(902, 0))

    component = bend_s(
        size=(50, 10),
        npoints=120,
        cross_section=cross_section,
        allow_min_radius_violation=True,
        width=0.8,
    )

    assert (902, 0) in component.layers
    assert all(port.dwidth == 0.8 for port in component.ports)


def test_get_min_sbend_size() -> None:
    size_x = get_min_sbend_size(size=(None, 10.0))
    assert isinstance(size_x, float)
    assert size_x > 0

    size_y = get_min_sbend_size(size=(10.0, None))
    assert isinstance(size_y, float)
    assert size_y > 0

    size = get_min_sbend_size(size=(None, 10.0), cross_section="strip", num_points=50)
    assert isinstance(size, float)
    assert size > 0

    custom_cross_section = cross_section(width=0.6, layer=(901, 0), radius=None)

    with pytest.raises(ValueError):
        get_min_sbend_size(size=(10.0, None), cross_section=custom_cross_section)

    with pytest.raises(ValueError):
        get_min_sbend_size(size=(10.0, 10.0))

    size = get_min_sbend_size(
        size=(40.0, None), cross_section="rib_heater_doped_via_stack", num_points=50
    )
    assert size == np.inf


def test_bezier_bend() -> None:
    from gdsfactory.components.bends.bend_s import bezier

    c = bezier()
    assert isinstance(c, gf.Component)
    assert len(c.ports) == 2

    c2 = bezier(control_points=((0.0, 0.0), (3.0, 0.0), (3.0, 1.0), (6.0, 1.0)))
    assert isinstance(c2, gf.Component)
    assert len(c2.ports) == 2

    c3 = bezier(
        control_points=((0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (8.0, 2.0)),
        npoints=250,
        cross_section="strip",
        allow_min_radius_violation=True,
    )
    assert isinstance(c3, gf.Component)
    assert len(c3.ports) == 2

    c4 = bezier(
        control_points=(
            (0.0, 0.0),
            (5.0, 0.0),
            (5.0, 0.0),
            (10.0, 0.0),
        ),
        npoints=100,
    )
    assert isinstance(c4, gf.Component)
    assert len(c4.ports) == 2


def test_bend_modified_hermite() -> None:
    for angle in [90, 180]:
        c = bend_modified_hermite(radius=15, angle=angle)
        assert isinstance(c, gf.Component)
        assert not isinstance(c, gf.ComponentAllAngle)

    c2 = bend_modified_hermite_all_angle(radius=20, angle=50)
    assert isinstance(c2, gf.ComponentAllAngle)

    c3 = bend_modified_hermite(layer=(902, 0))
    assert (902, 0) in c3.layers

    c4 = bend_modified_hermite(width1=0.5, width2=0.7)
    assert np.isclose(c4["o1"].width, 0.5)
    assert np.isclose(c4["o2"].width, 0.7)

    c5 = bend_modified_hermite(
        radius=15,
        inner_tangent_magnitude=20,
        outer_tangent_magnitude=25,
        allow_min_radius_violation=True,
    )
    c6 = bend_modified_hermite(
        radius=15,
        inner_tangent_magnitude=3,
        outer_tangent_magnitude=4,
        allow_min_radius_violation=True,
    )
    assert 0 < c6.info["min_bend_radius"] < c5.info["min_bend_radius"]


def test_bend_modified_hermite_allow_min_radius_violation() -> None:
    with pytest.raises(ValueError):
        bend_modified_hermite(radius=1)

    effective_bend_radius = 3.5
    c = bend_modified_hermite(
        radius=effective_bend_radius,
        inner_tangent_magnitude=4.5,
        outer_tangent_magnitude=5,
        width1=0.3,
        width2=0.2,
        allow_min_radius_violation=True,
    )
    assert 0 < c.info["min_bend_radius"] < effective_bend_radius


def test_bend_modified_hermite180() -> None:
    c = bend_modified_hermite180(radius=15, width1=0.6, width2=0.4)
    assert np.isclose(c["o1"].width, 0.6)
    assert np.isclose(c["o2"].width, 0.4)
    assert c["o1"].angle == c["o2"].angle


def test_bend_modified_hermite_s() -> None:
    effective_radius = 20
    c = bend_modified_hermite_s(radius=effective_radius)
    assert 0 < c.info["min_bend_radius"] < effective_radius
    assert np.isclose(
        np.abs(c["o2"].center[0] - c["o1"].center[0]), 2 * effective_radius
    )
    assert np.isclose(
        np.abs(c["o2"].center[1] - c["o1"].center[1]), 2 * effective_radius
    )


def test_bezier_explicit_angles_without_manhattan_snapping() -> None:
    """Explicit angles are used when the Manhattan snapping is disabled."""
    sampled = gf.components.bezier(with_manhattan_facing_angles=False)
    assert sampled.ports["o2"].orientation == pytest.approx(0.1033, abs=1e-4)

    c = gf.components.bezier(
        with_manhattan_facing_angles=False, start_angle=0, end_angle=0
    )
    assert c.info["start_angle"] == 0
    assert c.info["end_angle"] == 0
    assert c.ports["o1"].orientation == 180
    assert c.ports["o2"].orientation == 0


def test_bezier_explicit_zero_angle_is_not_snapped() -> None:
    """An explicit angle of 0 deg is not replaced by the snapped angle."""
    control_points = ((0.0, 0.0), (0.0, 5.0), (5.0, 10.0), (10.0, 10.0))
    snapped = gf.components.bezier(
        control_points=control_points, allow_min_radius_violation=True
    )
    assert snapped.info["start_angle"] == 90

    c = gf.components.bezier(
        control_points=control_points, start_angle=0, allow_min_radius_violation=True
    )
    assert c.info["start_angle"] == 0
    assert c.info["end_angle"] == 0
