"""A sweep tighter than half its width is drawn as the area it covers."""

from __future__ import annotations

import math

import gdsfactory as gf
import numpy as np
import pytest
from shapely.geometry import Polygon


def _outline_area(component: gf.Component, layer: tuple[int, int] = (1, 0)) -> float:
    """The summed area enclosed by the outlines, where crossing lobes cancel."""
    total = 0.0
    for polygon in component.get_polygons()[layer]:
        x, y = np.asarray(polygon).T
        total += abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    return total


def _assert_valid_snapped_contours(
    component: gf.Component, layer: tuple[int, int] = (1, 0)
) -> list[Polygon]:
    """Validate every snapped contour on `layer` as an OGC-simple polygon."""
    contours = component.polygon_contours(layer)
    assert contours
    polygons = [Polygon(contour.exterior, contour.holes) for contour in contours]
    for polygon in polygons:
        assert polygon.is_valid
        assert polygon.area > 0
    return polygons


@pytest.mark.parametrize("angle", [30, 90, 180])
@pytest.mark.parametrize("width", [2.2, 3.0, 5.0])
def test_tight_arc_does_not_cross_itself(angle: float, width: float) -> None:
    path = gf.path.arc(radius=1, angle=angle, npoints=100)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=width))
    _assert_valid_snapped_contours(component)
    assert _outline_area(component) == pytest.approx(component.area((1, 0)), abs=1e-3)


@pytest.mark.parametrize("width", [3.0, 5.0])
def test_full_tight_turn_is_the_disk_it_covers(width: float) -> None:
    path = gf.path.arc(radius=1, angle=360, npoints=100)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=width))
    _assert_valid_snapped_contours(component)
    radius = 1 + width / 2
    assert component.area((1, 0)) == pytest.approx(math.pi * radius**2, rel=2e-3)


def test_three_quarter_tight_turn_keeps_the_overlap() -> None:
    width = 5.0
    path = gf.path.arc(radius=1, angle=270, npoints=100)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=width))
    _assert_valid_snapped_contours(component)
    outer, inner = 1 + width / 2, width / 2 - 1
    expected = 0.75 * math.pi * outer**2 + 0.25 * math.pi * inner**2
    assert component.area((1, 0)) == pytest.approx(expected, rel=3e-3)


@pytest.mark.parametrize(
    ("points", "band"),
    [
        ([(0, 0), (1, 0), (1, 4)], (-2.0, 0.0)),
        ([(0, 0), (1, 0), (1, -4)], (0.0, 2.0)),
        ([(0, 0), (-1, 0), (-1, 4)], (0.0, 2.0)),
        ([(0, 0), (-1, 0), (-1, -4)], (-2.0, 0.0)),
    ],
)
def test_equal_lobe_crossed_quad_keeps_both_lobes(
    points: list[tuple[float, float]], band: tuple[float, float]
) -> None:
    """A crossed segment quad with zero signed area still keeps both lobes."""
    xs = gf.CrossSection("asym", [((1, 0), *band)], domain="optical")
    component = gf.path.extrude(gf.Path(points), cross_section=xs)
    polygons = _assert_valid_snapped_contours(component)
    assert sum(p.area for p in polygons) == pytest.approx(6.5, abs=1e-6)
    assert component.area((1, 0)) == pytest.approx(6.5, abs=1e-6)


def test_a_self_crossing_path_is_written_as_simple_polygons() -> None:
    path = gf.Path([(0, 0), (10, 10), (10, 0), (0, 10)])
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=1))
    _assert_valid_snapped_contours(component)


def test_a_wide_enough_bend_stays_one_polygon() -> None:
    path = gf.path.arc(radius=10, angle=90, npoints=100)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=3))
    _assert_valid_snapped_contours(component)
    (outline,) = component.get_polygons()[1, 0]
    assert len(outline) == 201


def test_bend_circular_tight_turn_matches_path_extrude() -> None:
    """`bend_circular` shares the native fold-resolving sweep with `path.extrude`."""
    xs = gf.cross_section.strip(width=5.0)
    # Physical minimum-radius policy still rejects a tight bend by default.
    with pytest.raises(ValueError, match="min_bend_radius"):
        gf.components.bend_circular(radius=1, angle=270, npoints=100, cross_section=xs)

    bend = gf.components.bend_circular(
        radius=1,
        angle=270,
        npoints=100,
        cross_section=xs,
        allow_min_radius_violation=True,
    )
    extruded = gf.path.extrude(
        gf.path.arc(radius=1, angle=270, npoints=100), cross_section=xs
    )
    bend_polygons = _assert_valid_snapped_contours(bend)
    extruded_polygons = _assert_valid_snapped_contours(extruded)
    assert bend.area((1, 0)) == pytest.approx(extruded.area((1, 0)), abs=1e-6)
    assert sum(p.area for p in bend_polygons) == pytest.approx(
        sum(p.area for p in extruded_polygons), abs=1e-6
    )


def test_wide_auxiliary_band_folds_without_violating_physical_radius() -> None:
    """A wide cladding band folds cleanly even when the core obeys `radius_min`."""
    core_layer, clad_layer = (1, 0), (2, 0)
    xs = gf.CrossSection(
        "wide_clad",
        [(core_layer, -0.25, 0.25), (clad_layer, -7.0, 7.0)],
        radius_min=5.0,
        domain="optical",
    )
    # Core radius meets `radius_min`, so no violation override is needed, even
    # though the auxiliary cladding extends beyond the bend radius.
    bend = gf.components.bend_circular(
        radius=5.0, angle=270, npoints=100, cross_section=xs
    )
    extruded = gf.path.extrude(
        gf.path.arc(radius=5.0, angle=270, npoints=100), cross_section=xs
    )

    core_polygons = _assert_valid_snapped_contours(bend, core_layer)
    assert len(core_polygons) == 1
    assert bend.area(core_layer) == pytest.approx(extruded.area(core_layer), abs=1e-6)

    clad_polygons = _assert_valid_snapped_contours(bend, clad_layer)
    assert bend.area(clad_layer) == pytest.approx(extruded.area(clad_layer), abs=1e-6)
    assert sum(p.area for p in clad_polygons) == pytest.approx(
        extruded.area(clad_layer), abs=1e-6
    )
