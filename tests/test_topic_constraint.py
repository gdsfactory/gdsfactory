import numpy as np
import pytest
from gdsfactory.component_functions import _geometry as geometry


@pytest.mark.parametrize(
    ("angle", "p", "expected"),
    [
        (90, 0.1, 8.624525410863557),
        (180, 0.1, 9.902496374335831),
        (45, 0.25, 6.767769781286866),
    ],
)
def test_topic_scale_and_direction(angle: float, p: float, expected: float) -> None:
    # Independent quadrature of the two transition integrals at 55 digits.
    points, rc = geometry.topic(10, angle, p)
    assert rc == pytest.approx(expected, abs=1e-9)
    mirrored, other = geometry.topic(20, -angle, p)
    assert other == pytest.approx(2 * expected, abs=2e-9)
    np.testing.assert_allclose(
        mirrored, np.asarray(points) * (2, -2), atol=1e-8, rtol=0
    )


def test_topic_radius_outside_the_bend() -> None:
    with pytest.raises(RuntimeError, match="no root"):
        geometry.topic(10, 270, 0.2)
