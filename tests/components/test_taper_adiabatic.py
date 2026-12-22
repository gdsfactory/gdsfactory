"""Adiabatic transitions reach both end faces, including after rescaling."""

import math

import gdsfactory as gf
import numpy as np
import pytest
from gdsfactory.component_functions.tapers.taper_adiabatic import neff_TE1550SOI_220nm
from scipy.integrate import quad


@pytest.mark.parametrize(("w1", "w2"), [(0.5, 5.0), (5.0, 0.5), (0.5, 2.0)])
@pytest.mark.parametrize(("length", "npoints"), [(0, 200), (12, 17), (30, 2000)])
def test_taper_end_faces(w1: float, w2: float, length: float, npoints: int) -> None:
    c = gf.c.taper_adiabatic(width1=w1, width2=w2, length=length, npoints=npoints)
    expected = length or abs(
        quad(lambda w: neff_TE1550SOI_220nm(w) * w / 1.55, w1, w2)[0]
    )
    assert c.ports["o2"].x == pytest.approx(expected, abs=1e-6)
    (polygon,) = c.get_polygons()[gf.get_layer_tuple("WG")]
    points = np.asarray(polygon)
    for x, port in [
        (points[:, 0].min(), c.ports["o1"]),
        (points[:, 0].max(), c.ports["o2"]),
    ]:
        assert x == pytest.approx(port.x, abs=0.0005)
        face = points[points[:, 0] == x, 1]
        assert face.min() == pytest.approx(-port.width / 2)
        assert face.max() == pytest.approx(port.width / 2)


def test_transition_adiabatic_reverses_the_whole_curve() -> None:
    # For neff = sqrt(w) and unit alpha and wavelength, integrate w**1.5.
    length = (2**2.5 - 1) / 2.5
    x, w = gf.path.transition_adiabatic(1, 2, math.sqrt, wavelength=1)
    xr, wr = gf.path.transition_adiabatic(2, 1, math.sqrt, wavelength=1)
    assert (x[0], x[-1]) == pytest.approx((0, length), abs=1e-7)
    assert (w[0], w[-1]) == (1, 2)
    np.testing.assert_allclose(w, (1 + 2.5 * x) ** 0.4, atol=1e-7)
    np.testing.assert_allclose(xr, x[-1] - x[::-1], atol=1e-12)
    np.testing.assert_allclose(wr, w[::-1])


def test_rescaling_keeps_the_optimal_midpoint() -> None:
    # Constant index gives a linear change in width squared along the taper.
    from gdsfactory.component_functions.tapers.taper_adiabatic import taper_adiabatic

    c = taper_adiabatic(width1=1, width2=3, length=12, npoints=3, neff_w=lambda w: 2)
    (polygon,) = c.get_polygons()[gf.get_layer_tuple("WG")]
    middle = sorted(y for x, y in polygon if x == 6)
    assert middle == pytest.approx([-math.sqrt(5) / 2, math.sqrt(5) / 2], abs=0.0005)


def test_transition_hits_max_length_exactly() -> None:
    x, w = gf.path.transition_adiabatic(
        1, 2, lambda width: 2, wavelength=1, max_length=3, num_points_ODE=4
    )
    assert (x[-1], w[-1]) == pytest.approx((3, 2))
    assert np.all(np.diff(x) > 0)


def test_adiabatic_transition_too_long() -> None:
    with pytest.raises(ValueError, match="max_length"):
        gf.c.taper_adiabatic(max_length=12)
    with pytest.raises(ValueError, match="max_length"):
        gf.path.transition_adiabatic(2, 1, math.sqrt, max_length=1)


def test_constant_width_needs_an_explicit_length() -> None:
    with pytest.raises(ValueError, match="positive length"):
        gf.c.taper_adiabatic(width1=1, width2=1)
    c = gf.c.taper_adiabatic(width1=1, width2=1, length=10)
    assert c.bbox() == ((0, -0.5), (10, 0.5))


def test_invalid_adiabatic_curve() -> None:
    with pytest.raises(ValueError, match="num_points_ODE"):
        gf.path.transition_adiabatic(1, 2, math.sqrt, num_points_ODE=1)
    with pytest.raises(ValueError, match="alpha"):
        gf.path.transition_adiabatic(1, 2, math.sqrt, alpha=0)
    with pytest.raises(ValueError, match="increasing positions"):
        gf.path.transition_adiabatic(1, 2, lambda width: -1)
