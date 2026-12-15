import pytest

import gdsfactory as gf


@pytest.mark.decided(
    reason="gdsfactory10 does not carry gdsfactory9's `is_gf_cell` flag; `get_factories.is_cell` recognizes a gdsfactory10 cell, covered by test_is_cell"
)
def test_is_gf_cell() -> None:
    @gf.cell
    def with_no_paren() -> gf.Component:
        return gf.Component()

    @gf.cell()
    def with_paren() -> gf.Component:
        return gf.Component()

    @gf.cell(basename="my_component")
    def with_args() -> gf.Component:
        return gf.Component()

    assert getattr(with_no_paren, "is_gf_cell", None) is True
    assert getattr(with_paren, "is_gf_cell", None) is True
    assert getattr(with_args, "is_gf_cell", None) is True


@pytest.mark.decided(
    reason="gdsfactory10 has no virtual cells: `vcell` is `cell` with a warning, and the `is_gf_vcell` flag is not carried"
)
def test_is_gf_vcell() -> None:
    @gf.vcell
    def with_no_paren() -> gf.ComponentAllAngle:
        return gf.ComponentAllAngle()

    @gf.vcell()
    def with_paren() -> gf.ComponentAllAngle:
        return gf.ComponentAllAngle()

    @gf.vcell(basename="my_component")
    def with_args() -> gf.ComponentAllAngle:
        return gf.ComponentAllAngle()

    assert getattr(with_no_paren, "is_gf_vcell", None) is True
    assert getattr(with_paren, "is_gf_vcell", None) is True
    assert getattr(with_args, "is_gf_vcell", None) is True
