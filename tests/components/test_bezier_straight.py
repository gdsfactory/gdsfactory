"""A bezier may be a straight line, which has no bend radius to record."""

from __future__ import annotations

import gdsfactory as gf
import pytest


def test_a_bezier_with_its_points_on_a_line_builds() -> None:
    c = gf.components.bezier(control_points=((0, 0), (10, 0), (10, 0), (20, 0)))
    assert c["o2"].center == (20, 0)
    assert c.info["length"] == 20
    assert "min_bend_radius" not in c.info


def test_an_adiabatic_coupler_may_keep_its_input_spacing() -> None:
    c = gf.components.coupler_adiabatic(input_wg_sep=1, output_wg_sep=3)
    assert c["o2"].y - c["o1"].y == pytest.approx(1.5)
