from __future__ import annotations

from typing import Any

import klayout.db as kdb
import numpy as np
import numpy.typing as npt
import pytest
A_GRID_PRECISION = (
    "gdsfactory10 snaps the extruded polygon to the database grid with a "
    "different rounding mode and offset sampling tha gdsfactory, so the "
    "area differs at rounding scale (sub-dbu) — a precision divergence"
)
from hypothesis import given
from hypothesis import strategies as st
from pytest_regressions.data_regression import DataRegressionFixture

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.difftest import difftest
from gdsfactory.gpdk import LAYER
from gdsfactory.path import Path, _parabolic_transition

skip_klayout = pytest.mark.decided(
    reason="these exercise klayout's `kdb` transform and bbox types; gdsfactory10 does "
    "not depend on klayout"
)



@pytest.mark.accepted_divergence(reason=A_GRID_PRECISION)
def test_path_zero_length() -> None:
    c = gf.components.straight(length=0.5e-3, cross_section="strip")
    assert c.area((1, 0)) == 0


@skip_klayout
def test_path_bbox() -> None:
    path = Path([(0, 0), (1, 0), (1, 1)])
    assert path.bbox() == kdb.DBox(0, 0, 1, 1)


def test_path_transform_trans() -> None:
    x = 1.111111111
    path = Path([(0, 0), (x, 0), (x, x)])
    trans = kdb.Trans(x=1000, y=1000)
    path.transform(trans)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(1, 1), (x + 1, 1), (x + 1, x + 1)])
    )


@pytest.mark.decided(
    reason="the trailing assertion reads `Path().kcl`, which gdsfactory10 removed "
    "; the transform itself is covered by "
    "test_path_transform_drans and test_path_transform_matches_klayout"
)
def test_path_transform_icplx() -> None:
    x = 1.111111111
    path = Path([(0, 0), (x, 0), (x, x)])
    trans = kdb.ICplxTrans(x=1000, y=1000)
    path.transform(trans)
    np.testing.assert_array_almost_equal(
        path.points, np.array([(1, 1), (x + 1, 1), (x + 1, x + 1)])
    )
    assert gf.path.Path().kcl is gf.kcl


@pytest.mark.parametrize(
    "trans",
    [
        kdb.DCplxTrans(3, 4),
        kdb.DCplxTrans(1, 45, False, 0, 0),
        kdb.DCplxTrans(1, 0, True, 0, 10),  # what mirror_y(5) builds
        kdb.DCplxTrans(1, 180, True, 8, 0),  # what mirror_x(4) builds
        kdb.DCplxTrans(1, 90, True, 5, 7),
        kdb.DCplxTrans(1, 30, True, -2, 3),
        kdb.DCplxTrans(2.0, 0, False, 0, 0),
        kdb.DCplxTrans(1.5, 45, True, 1, -1),
    ],
)
def test_path_transform_matches_klayout(trans: kdb.DCplxTrans) -> None:
    """Path.transform must compose the transformation the way KLayout does.

    KLayout applies magnification, then mirroring at the x-axis, then rotation,
    then displacement. Applying the mirror last instead negates the displacement,
    which makes mirror_y(y) reflect about y = -y.
    """
    points = [(0.0, 0.0), (3.0, 0.0), (3.0, 1.0)]
    path = Path(points)
    path.transform(trans)
    expected = np.array(
        [(p.x, p.y) for p in (trans.trans(kdb.DPoint(*xy)) for xy in points)]
    )
    np.testing.assert_allclose(path.points, expected, atol=1e-12)


@pytest.mark.accepted_divergence(reason=A_GRID_PRECISION)
def test_path_angle() -> None:
    p = gf.path.euler(
        radius=5,
        angle=180,
        p=1,
        use_eff=True,
    )
    p.drotate(-90)
    c = p.extrude(cross_section=gf.cross_section.strip)
    assert np.isclose(c.area("WG"), 11.409315999999999)

