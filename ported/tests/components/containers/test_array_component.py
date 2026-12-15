from unittest.mock import Mock

import pytest

import gdsfactory as gf


@pytest.mark.accepted_divergence(
    "`post_process` is a cell parameter, so the persistent store caches "
    "the realized cell and the side effect runs only on a cold store "
    "; gdsfactory's cache is per-process, so it always "
    "reruns"
)
def test_array_post_process() -> None:
    mock_post_process = Mock()

    def my_post_process(component: gf.Component) -> None:
        mock_post_process(component)

    gf.components.array(post_process=[my_post_process])
    mock_post_process.assert_called_once()
