"""The end faces of an extruded path lie on its ports."""

from __future__ import annotations

import math

import gdsfactory as gf
import numpy as np
import pytest


@pytest.mark.parametrize("npoints", [20, 50, 720])
@pytest.mark.parametrize("angle", [90, -90, 180])
def test_arc_ends_are_square_to_the_ports(angle: float, npoints: int) -> None:
    path = gf.path.arc(radius=30, angle=angle, npoints=npoints)
    cross_section = gf.cross_section.cross_section(width=10, layer=(1, 0))
    component = gf.path.extrude(path, cross_section=cross_section)
    vertices = np.vstack(component.get_polygons()[1, 0])
    for port in component.ports:
        along = np.radians(port.orientation + 90)
        for side in (-5, 5):
            corner = np.asarray(port.center) + side * np.array(
                [np.cos(along), np.sin(along)]
            )
            assert np.linalg.norm(vertices - corner, axis=1).min() < 0.0015


def test_implicit_headings_use_the_same_unrounded_segment_as_the_faces() -> None:
    # The 0.4 nm rise disappears on the grid but matters across a 2 µm face.
    c = gf.Component()
    xs = gf.cross_section.strip(width=2)
    gf.extrude(c, xs, [(0, 0), (0.01, 0.0004), (10, 0.4)])
    heading = math.atan2(0.0004, 0.01)
    assert c.ports["o1"].orientation == pytest.approx(180 + math.degrees(heading))
    normal = np.array([-math.sin(heading), math.cos(heading)])
    vertices = np.vstack(c.get_polygons()[1, 0])
    for side in (-1, 1):
        assert np.linalg.norm(vertices - side * normal, axis=1).min() < 0.001


def test_auxiliary_port_sits_on_its_end_face() -> None:
    sections = (((1, 0), -0.5, 0.5), ((2, 0), 0.5, 2.5))
    cross_section = gf.cross_section.cross_section(width=None, sections=sections)
    path = gf.path.arc(radius=30, angle=90, npoints=20)
    component = gf.path.extrude(
        path,
        cross_section=cross_section,
        ports={0: ("o1", "o2"), 1: ("a1", "a2")},
    )
    for name, index in (("a1", 0), ("a2", -1)):
        port = component.ports[name]
        heading = math.radians(port.orientation + (180 if index == 0 else 0))
        centre = 1.5 * np.array([math.sin(heading), -math.cos(heading)])
        expected = np.asarray(path.points[index]) + centre
        assert port.center == pytest.approx(tuple(expected), abs=0.001)


def test_mirrored_path_extrudes_across_its_reflected_heading() -> None:
    path = gf.Path([(0, 0), (10, 0)]).mirror((0, 0), (1, 1))
    assert path.start_angle == pytest.approx(90.0)
    assert path.end_angle == pytest.approx(90.0)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=2))
    assert component.area((1, 0)) == pytest.approx(20.0, rel=1e-3)
    assert component.xmin == pytest.approx(-1.0)
    assert component.xmax == pytest.approx(1.0)
