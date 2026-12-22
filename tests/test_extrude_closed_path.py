"""A path that ends where it starts is swept all the way round."""

from __future__ import annotations

import gdsfactory as gf
import pytest


def test_closed_square_keeps_its_last_side() -> None:
    path = gf.Path([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=1))
    # Four mitered corners: the 10 by 10 ring grown by 0.5 on each side.
    assert component.area((1, 0)) == pytest.approx(40.0)
    assert component["o1"].center == component["o2"].center == (0, 0)


def test_retraced_closed_path_is_an_open_strip() -> None:
    path = gf.Path([(0, 0), (10, 0), (0, 0)])
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=1))
    assert component.area((1, 0)) == pytest.approx(10.0)


@pytest.mark.parametrize("npoints", [13, 100])
def test_full_turn_closes(npoints: int) -> None:
    path = gf.path.arc(radius=10, angle=360, npoints=npoints)
    component = gf.path.extrude(path, cross_section=gf.cross_section.strip(width=1))
    assert component.area((1, 0)) == pytest.approx(path.length(), rel=1e-3)
    contours = component.polygon_contours((1, 0))
    assert len(contours) == 1


def test_closed_path_accepts_periodic_width_function() -> None:
    path = gf.Path([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
    component = gf.path.extrude(
        path, cross_section=gf.cross_section.strip(), width_function=lambda t: 1.0
    )
    assert component.area((1, 0)) == pytest.approx(40.0)


def test_closed_path_rejects_nonperiodic_width_function() -> None:
    path = gf.Path([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
    with pytest.raises(ValueError, match="periodic"):
        gf.path.extrude(
            path,
            cross_section=gf.cross_section.strip(),
            width_function=lambda t: 0.5 + t,
        )
