from __future__ import annotations

import pytest

import gdsfactory as gf


@pytest.mark.decided(
    reason="asserts identity with kfactory's `kf.DCrossSection`/`DAsymmetricCrossSection`; gdsfactory10 does not depend on kfactory"
)
def test_cross_section_aliases() -> None:
    import kfactory as kf

    assert gf.SymmetricCrossSection is kf.DCrossSection
    assert gf.AsymmetricCrossSection is kf.DAsymmetricCrossSection
    assert gf.CrossSection == kf.DCrossSection | kf.DAsymmetricCrossSection
    assert not hasattr(gf, "Section")
