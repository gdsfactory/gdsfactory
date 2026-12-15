"""A gdsfactory `xsection` argument gdsfactory10 does not honor is accepted and dropped.

The root `gdsfactory.xsection` carries a `@mirrors` declaration,
so `@xsection(xs_container=…)` (and a downstream extension's `xs_default_mapping`)
warn instead of raising `TypeError`. Runs under `just python-test`.
"""

import pathlib
import warnings

import gdsfactory as gf
from gdsfactory._migration import GdsfDivergenceWarning


def _body(width: float = 0.5) -> gf.CrossSection:
    return gf.CrossSection("strip", [((1, 0), -width / 2, width / 2)])


def test_xs_container_warns_and_is_dropped(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.xsection(xs_container={})
        def demo_strip(width: "float" = 0.5) -> gf.CrossSection:
            return _body(width)

    assert len(caught) == 1, [str(w.message) for w in caught]
    assert issubclass(caught[0].category, GdsfDivergenceWarning)
    assert "xs_container" in str(caught[0].message)
    assert "registry" in str(caught[0].message)
    assert demo_strip(width=0.3) is not None


def test_xs_default_mapping_warns(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.xsection(xs_default_mapping={})
        def demo_strip(width: "float" = 0.5) -> gf.CrossSection:
            return _body(width)

    assert len(caught) == 1, [str(w.message) for w in caught]
    assert "xs_default_mapping" in str(caught[0].message)


def test_honored_forms_do_not_warn(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.xsection
        def bare(width: "float" = 0.5) -> gf.CrossSection:
            return _body(width)

        @gf.xsection(name="proj.demo_strip")
        def named(width: "float" = 0.5) -> gf.CrossSection:
            return _body(width)

    assert [str(w.message) for w in caught] == []
    assert bare is not None and named is not None
