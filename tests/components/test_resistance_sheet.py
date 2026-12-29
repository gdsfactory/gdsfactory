"""The bar layers of `resistance_sheet`."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("offset", [1.0, -1.0])
def test_offset_is_per_edge_on_every_layer(offset: float) -> None:
    """The same offset gives the same bar on the first layer and on the others."""
    c = gf.components.resistance_sheet(
        width=10,
        pad_size=(50, 50),
        pad_pitch=100,
        layers=("HEATER", "M1"),
        layer_offsets=(offset, offset),
    )
    bars = [(inst.xsize, inst.ysize) for inst in list(c.insts)[:2]]
    size = pytest.approx((50 + 2 * offset, 10 + 2 * offset))
    assert bars == [size, size]
