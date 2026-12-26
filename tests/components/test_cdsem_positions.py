"""The `positions` of the CD-SEM sweeps."""

from __future__ import annotations

import gdsfactory as gf
import pytest


@pytest.mark.parametrize(
    ("cell", "sweep"),
    [
        ("cdsem_straight", {"widths": (0.4, 0.5, 0.6, 0.8)}),
        ("cdsem_coupler", {"gaps": (0.15, 0.2, 0.25, 0.3)}),
    ],
)
def test_zero_is_a_position(cell: str, sweep: dict[str, tuple[float, ...]]) -> None:
    """0 places a line at y = 0; only None repeats the position before it."""
    c = gf.get_component(cell, **sweep, positions=(20, 0, None, 40), text=None)
    assert [inst.ymin for inst in c.insts] == pytest.approx([20, 0, 0, 40])
