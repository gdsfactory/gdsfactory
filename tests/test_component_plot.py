"""Test Component.plot() pixel buffer options functionality."""

import pytest

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.typings import PixelBufferOptions


class TestComponentPlot:
    """Test suite for Component.plot()."""

    @pytest.fixture(scope="class")
    def component_under_test(self) -> Component:
        return gf.components.straight(length=10, width=0.5)

    def test_plot_no_options(self, component_under_test: Component) -> None:
        component_under_test.plot()

        fig = component_under_test.plot(return_fig=True)
        assert fig is not None

    def test_plot_with_empty_pixel_buffer_options(
        self, component_under_test: Component
    ) -> None:
        """Test plot() with empty pixel_buffer_options dict."""
        options: PixelBufferOptions = {}
        fig = component_under_test.plot(pixel_buffer_options=options, return_fig=True)
        assert fig is not None

    def test_plot_with_all_pixel_buffer_options(
        self, component_under_test: Component
    ) -> None:
        """Test plot() with all available pixel buffer options."""
        options: PixelBufferOptions = {
            "width": 1024,
            "height": 768,
            "linewidth": 2,
            "oversampling": 1,
            "resolution": 1.5,
        }
        fig = component_under_test.plot(pixel_buffer_options=options, return_fig=True)
        assert fig is not None
