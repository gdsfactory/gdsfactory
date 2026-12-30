"""Tests for multi-stage mzi_lattice."""

from __future__ import annotations

import gdsfactory as gf


def test_mzi_lattice_default_two_couplers() -> None:
    c = gf.components.mzi_lattice()
    assert sorted(p.name for p in c.ports) == ["o1", "o2", "o3", "o4"]
    assert len(c.insts) == 1


def test_mzi_lattice_three_couplers() -> None:
    c = gf.components.mzi_lattice(
        coupler_lengths=(10.0, 20.0, 30.0),
        coupler_gaps=(0.2, 0.3, 0.25),
        delta_lengths=(10.0, 20.0),
    )
    assert sorted(p.name for p in c.ports) == ["o1", "o2", "o3", "o4"]
    assert len(c.insts) == 2


def test_mzi_lattice_four_couplers() -> None:
    c = gf.components.mzi_lattice(
        coupler_lengths=(10.0, 20.0, 30.0, 40.0),
        coupler_gaps=(0.2, 0.3, 0.25, 0.2),
        delta_lengths=(10.0, 20.0, 30.0),
    )
    assert sorted(p.name for p in c.ports) == ["o1", "o2", "o3", "o4"]
    assert len(c.insts) == 3
