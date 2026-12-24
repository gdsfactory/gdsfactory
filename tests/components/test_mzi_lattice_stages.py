"""Lattices of more than one stage: each stage goes on from both arms before it."""

from __future__ import annotations

import gdsfactory as gf
import pytest


def _mmi_lattice(gaps: tuple[float, ...], deltas: tuple[float, ...]) -> gf.Component:
    n = len(gaps)
    return gf.components.mzi_lattice_mmi(
        coupler_widths=(0.0,) * n,
        coupler_widths_tapers=(1.0,) * n,
        coupler_lengths_tapers=(10.0,) * n,
        coupler_lengths_mmis=(5.5,) * n,
        coupler_widths_mmis=(5.0,) * n,
        coupler_gaps_mmis=gaps,
        taper_functions_mmis=("taper",) * n,
        straight_functions_mmis=("straight",) * n,
        cross_sections_mmis=("strip",) * n,
        delta_lengths=deltas,
    )


def test_a_lattice_of_couplers_has_the_length_of_all_its_stages() -> None:
    c = gf.components.mzi_lattice(
        coupler_lengths=(10, 20, 30),
        coupler_gaps=(0.1, 0.2, 0.3),
        delta_lengths=(10, 30),
    )
    # gdsfactory 9.51.
    assert c.area((1, 0)) == pytest.approx(302.241836, abs=1e-3)
    assert c["o1"].center == pytest.approx((-10, -1.7))
    assert c["o4"].center == pytest.approx((210, -1.7))
    assert c["o3"].center == pytest.approx((210, 2.3))


def test_a_lattice_of_mmis_has_the_length_of_all_its_stages() -> None:
    c = _mmi_lattice((0.25, 0.25, 0.25), (10, 20))
    # gdsfactory 9.51.
    assert c.area((1, 0)) == pytest.approx(348.597424, abs=1e-3)
    assert c["o4"].center == pytest.approx((166.5, -0.625))
    assert c["o3"].center == pytest.approx((166.5, 0.625))


def test_a_stage_is_spaced_for_the_coupler_before_it() -> None:
    c = _mmi_lattice((0.25, 0.5, 1.0, 0.25), (10, 20, 30))
    # The outer couplers are alike, so the lattice ends at the heights it began.
    assert c["o4"].center[1] == pytest.approx(c["o1"].center[1])
    assert c["o3"].center[1] == pytest.approx(c["o2"].center[1])
