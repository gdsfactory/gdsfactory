"""Test Component.plot() pixel buffer options functionality."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import gdsfactory as gf
import pytest
from gdsfactory.component import Component
from gdsfactory.typings import PixelBufferOptions

_skip_matplotlib_fig = pytest.mark.accepted_divergence(
    reason="gdsfactory10's Component.plot is gdsfactory.plot — the headless gdsf-scene renderer "
    "returning PNG bytes, not a matplotlib figure, so there is "
    "no figure or axes to inspect"
)


@runtime_checkable
class _Figure(Protocol):
    def get_size_inches(self) -> Sequence[float]: ...


class TestComponentPlot:
    """Test suite for Component.plot()."""

    @pytest.fixture(scope="class")
    def component_under_test(self) -> Component:
        return gf.components.straight(length=10, width=0.5)

    @_skip_matplotlib_fig
    def test_plot_with_ax_as_argument(self, component_under_test: Component) -> None:
        """Test plot() with ax argument."""
        import matplotlib.pyplot as plt

        _fig, ax = plt.subplots()
        returned_fig = component_under_test.plot(ax=ax, return_fig=True)
        # If no exceptions are raised, the test passes
        assert returned_fig is ax.figure

    @_skip_matplotlib_fig
    def test_plot_with_custom_dimensions(self, component_under_test: Component) -> None:
        """Test plot() with custom width and height."""
        options: PixelBufferOptions = {"width": 1600, "height": 1200}
        fig = component_under_test.plot(pixel_buffer_options=options, return_fig=True)
        assert isinstance(fig, _Figure)

        # Figure size should be proportional to pixel dimensions
        size = fig.get_size_inches()
        assert size[0] > 0 and size[1] > 0

    @_skip_matplotlib_fig
    def test_plot_different_resolutions_produce_different_sizes(
        self, component_under_test: Component
    ) -> None:
        """Test that different resolutions actually affect output."""
        # Default resolution
        fig_default = component_under_test.plot(return_fig=True)
        assert isinstance(fig_default, _Figure)
        default_size = fig_default.get_size_inches()

        # High resolution
        options_high: PixelBufferOptions = {"width": 1600, "height": 1200}
        fig_high = component_under_test.plot(
            pixel_buffer_options=options_high, return_fig=True
        )
        assert isinstance(fig_high, _Figure)
        high_size = fig_high.get_size_inches()

        # Low resolution
        options_low: PixelBufferOptions = {"width": 400, "height": 300}
        fig_low = component_under_test.plot(
            pixel_buffer_options=options_low, return_fig=True
        )
        assert isinstance(fig_low, _Figure)
        low_size = fig_low.get_size_inches()

        # Sizes should be different
        assert tuple(default_size) != tuple(high_size)
        assert tuple(default_size) != tuple(low_size)
        assert tuple(high_size) != tuple(low_size)
