"""Tests for `@cell(post_process=...)`: the functions run, without a warning.

Runs under `just python-test`.
"""

import pathlib
import warnings

import gdsfactory as gf


def test_post_process_runs_without_a_warning(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    calls = []

    def hook(component: gf.Component) -> None:
        calls.append(component)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.cell(post_process=[hook])
        def hooked(length: "float" = 1.0) -> gf.Component:
            component = gf.Component("hooked")
            component.add_rectangle((1, 0), 0, 0, length, 1.0)
            return component

    assert [str(w.message) for w in caught] == []

    built = hooked()
    assert len(calls) == 1, "the post_process hook runs once, on the build"
    assert built is not None


def test_no_post_process_does_not_warn(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.cell
        def plain(length: "float" = 1.0) -> gf.Component:
            component = gf.Component("plain")
            component.add_rectangle((1, 0), 0, 0, length, 1.0)
            return component

    assert [str(w.message) for w in caught] == []
