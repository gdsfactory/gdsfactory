"""Tests for gdsfactory `cell` arguments gdsfactory10 does not honor.

The `@mirrors` declaration on `gdsfactory.cell` accepts and drops every gdsfactory
`cell` keyword it does not implement, with one `GdsfDivergenceWarning` per
call. Runs under `just python-test`.
"""

import pathlib
import warnings
from collections.abc import Callable

import gdsfactory as gf
from gdsfactory._migration import GdsfDivergenceWarning


def _cell(**kwargs: object) -> Callable[..., gf.Component]:
    @gf.cell(**kwargs)
    def made(length: "float" = 1.0) -> gf.Component:
        component = gf.Component("made")
        component.add_rectangle((1, 0), 0, 0, length, 1.0)
        return component

    return made


def test_kfactory_mechanic_is_ignored_with_one_warning(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        made = _cell(cache={})

    assert len(caught) == 1, [str(w.message) for w in caught]
    assert issubclass(caught[0].category, GdsfDivergenceWarning)
    assert "cache" in str(caught[0].message)
    assert "store" in str(caught[0].message)
    assert made() is not None


def test_removed_port_arguments_warn_with_their_reason(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    for argument, reason in (
        ("snap_ports", "snapping happens when GDS is written"),
        ("add_port_layers", "no netlist layer mapping"),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            made = _cell(**{argument: False})

        assert len(caught) == 1, [str(w.message) for w in caught]
        assert issubclass(caught[0].category, GdsfDivergenceWarning)
        message = str(caught[0].message)
        assert argument in message
        assert "gdsfactory10 has removed it" in message
        assert reason in message
        assert made() is not None


def test_typo_warns(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _cell(lenght=1.0)

    assert len(caught) == 1, [str(w.message) for w in caught]
    assert "lenght" in str(caught[0].message)


def test_honored_arguments_do_not_warn(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.cell
        def bare(length: "float" = 1.0) -> gf.Component:
            return gf.Component()

        @gf.cell(
            symbol="straight",
            schematic="circuits/x.json",
            tags=("bends",),
            basename="b",
        )
        def full(length: "float" = 1.0) -> gf.Component:
            return gf.Component()

    assert [str(w.message) for w in caught] == []
    assert bare is not None and full is not None
