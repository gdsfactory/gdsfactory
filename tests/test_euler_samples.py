import numpy as np
from gdsfactory.component_functions import _geometry as geometry


def test_euler_samples_are_independent_of_radius_and_mirror() -> None:
    small = geometry.euler(10, 90, npoints=120)
    expected = np.asarray(small) * (2, -2)
    small[1] = (1000.0, 1000.0)
    large = geometry.euler(20, -90, npoints=120)
    np.testing.assert_array_equal(large, expected)
