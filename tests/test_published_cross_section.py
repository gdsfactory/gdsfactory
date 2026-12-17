"""A realized cross-section's identity belongs to its own call."""

import gdsfactory as gf
import pytest


@gf.xsection
def _rail(width: float = 1.0) -> gf.CrossSection:
    return gf.rect((71, 2), width)


@gf.xsection
def _alias(source: gf.CrossSection | None = None) -> gf.CrossSection:
    assert source is not None
    return source


@gf.cell
def _measurement(xs: gf.CrossSection | None = None) -> gf.Component:
    assert xs is not None
    c = gf.Component()
    c.add_rectangle((1, 0), 0, 0, xs.width, 2)
    return c


def test_returning_an_argument_does_not_rebind_it() -> None:
    rail = _rail()
    identity = rail.name, rail.reference, rail.revision
    for _ in range(2):
        alias = _alias(rail)
        assert (rail.name, rail.reference, rail.revision) == identity
        assert alias is not rail
        assert alias == rail
        assert alias.reference != rail.reference
        assert alias.name.endswith("._alias")


@pytest.mark.parametrize("field", ["name", "reference", "revision"])
def test_profile_identity_is_read_only_even_on_hits(field: str) -> None:
    for _ in range(2):
        narrow, wide = _rail(2), _rail(4)
        with pytest.raises(AttributeError):
            setattr(narrow, field, getattr(wide, field))
        assert _measurement(narrow).dxsize == 2
        assert _measurement(wide).dxsize == 4
