from __future__ import annotations

import warnings

import gdsfactory as gf
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------
# Coordinates in GDS are typically in microns; keep values reasonable.
_grid_values = st.floats(
    min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False
)
_nm_values = st.sampled_from([0.1, 0.5, 1, 2])
_grid_factors = st.sampled_from([1, 2])


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------
@given(x=_grid_values)
def test_snap_to_grid_idempotent(x: float) -> None:
    """Snapping an already-snapped value should be a no-op."""
    snapped = gf.snap.snap_to_grid(x)
    assert gf.snap.snap_to_grid(snapped) == snapped


@given(x=_grid_values)
def test_snap_to_grid2x_idempotent(x: float) -> None:
    """snap_to_grid2x should also be idempotent."""
    snapped = gf.snap.snap_to_grid2x(x)
    assert gf.snap.snap_to_grid2x(snapped) == snapped


@given(x=_grid_values, nm=_nm_values, grid_factor=_grid_factors)
def test_snap_to_grid_bounded_error(x: float, nm: float, grid_factor: int) -> None:
    """The snap error must not exceed half the effective grid size."""
    snapped = gf.snap.snap_to_grid(x, nm=nm, grid_factor=grid_factor)
    grid_um = (nm / 1000) * grid_factor
    assert abs(snapped - x) <= grid_um / 2 + 1e-12


@given(x=_grid_values, nm=_nm_values, grid_factor=_grid_factors)
def test_snap_to_grid_explicit_nm_idempotent(
    x: float, nm: float, grid_factor: int
) -> None:
    """Snapping with explicit nm and grid_factor is idempotent."""
    snapped = gf.snap.snap_to_grid(x, nm=nm, grid_factor=grid_factor)
    assert gf.snap.snap_to_grid(snapped, nm=nm, grid_factor=grid_factor) == snapped


@given(
    x=st.floats(min_value=0.001, max_value=1e3, allow_nan=False, allow_infinity=False)
)
def test_snap_to_grid_preserves_sign_symmetry(x: float) -> None:
    """snap(x) and snap(-x) should be symmetric up to sign (within one grid step)."""
    pos = gf.snap.snap_to_grid(x, nm=1)
    neg = gf.snap.snap_to_grid(-x, nm=1)
    # Due to round-half-up, |snap(x)| and |snap(-x)| may differ by at most one grid step
    assert abs(abs(pos) - abs(neg)) <= 0.001 + 1e-12


@given(
    x=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
)
def test_snap_point_on_grid_after_snap(x: float, y: float) -> None:
    """Snapping a 2-D point should be idempotent."""
    snapped = gf.snap.snap_to_grid(np.array([x, y]))
    re_snapped = gf.snap.snap_to_grid(snapped)
    np.testing.assert_array_equal(snapped, re_snapped)


# ---------------------------------------------------------------------------
# Original regression tests (kept for exact-value coverage)
# ---------------------------------------------------------------------------
def test_snap_to_grid() -> None:
    assert gf.snap.snap_to_grid(1.1e-3) == 0.001


def test_snap_to_2nm_grid() -> None:
    assert gf.snap.snap_to_grid2x(1.1e-3) == 0.002
    assert gf.snap.snap_to_grid2x(3.1e-3) == 0.004


def test_is_on_1x_grid() -> None:
    assert not gf.snap.is_on_grid(0.1e-3)
    assert gf.snap.is_on_grid(1e-3)


def test_is_on_2x_grid() -> None:
    assert not gf.snap.is_on_grid(1.1e-3, nm=2)
    assert not gf.snap.is_on_grid(1e-3, nm=2)
    assert gf.snap.is_on_grid(2e-3, nm=2)


def test_is_on_grid_accepts_every_grid_value() -> None:
    assert all(gf.snap.is_on_grid(n / 1000) for n in range(1, 20001))
    for n in range(1, 10001):
        assert gf.snap.is_on_grid(2 * n / 1000, nm=2)
        assert gf.snap.is_on_grid(2 * n / 1000, grid_factor=2)
    for offset in (0.0001, 0.0005):
        assert not any(gf.snap.is_on_grid(n / 1000 + offset) for n in range(1, 1001))


def test_warn_if_not_on_grid_is_silent_on_grid_values() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gf.snap.warn_if_not_on_grid(0.57)


def test_is_on_grid_matches_assert_on_grid() -> None:
    for value in (0.35, 0.57, [0.35, 0.57], 1.0 + 4e-7, 1.0004, float("nan")):
        if gf.snap.is_on_grid(value):
            gf.snap.assert_on_grid(value)
        else:
            with pytest.raises(ValueError):
                gf.snap.assert_on_grid(value)
    assert not gf.snap.is_on_grid(1.0 + 4e-7)


def test_snap_to_grid_rounding() -> None:
    assert gf.snap.snap_to_grid(0.00149, nm=1) == 0.001
    assert gf.snap.snap_to_grid(0.0015, nm=1) == 0.002
    assert gf.snap.snap_to_grid(0.00151, nm=1) == 0.002

    assert gf.snap.snap_to_grid(-0.00149, nm=1) == -0.001
    assert gf.snap.snap_to_grid(-0.0015, nm=1) == -0.001
    assert gf.snap.snap_to_grid(-0.00151, nm=1) == -0.002


def test_snap_to_grid_grid_factor_applies_with_explicit_nm() -> None:
    """grid_factor must scale the grid even when nm is explicitly set."""
    assert gf.snap.snap_to_grid(0.0012, nm=2) == 0.002
    assert gf.snap.snap_to_grid(0.0012, grid_factor=2) == 0.002
    assert gf.snap.snap_to_grid(0.0012, nm=1, grid_factor=2) == 0.002
    assert gf.snap.snap_to_grid2x(0.0012, nm=2) == 0.0
    assert (
        gf.snap.snap_to_grid(0.0037, nm=4)
        == gf.snap.snap_to_grid2x(0.0037, nm=2)
        == 0.004
    )
