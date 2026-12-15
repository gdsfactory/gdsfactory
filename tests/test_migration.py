"""Tests for the mirrored-callable argument guard, `gdsfactory._migration`.

Runs under `just python-test` and as a plain script
(`python tests/test_migration.py`).
"""

import pathlib
import warnings
from typing import Annotated

import gdsfactory as gf
import pytest
from gdsfactory._migration import (
    GdsfDivergenceWarning,
    MirrorAdded,
    MirrorAlternative,
    MirrorCategory,
    MirrorPending,
    MirrorRemoved,
    MirrorReview,
    MirrorTypeDivergence,
    mirrors,
)


@mirrors("gdsfactory.routing.route_single", alternative={"layer": "cross_section"})
def route_single(
    component: "gf.Component",
    port1: "gf.Port",
    port2: "gf.Port",
    *,
    cross_section: "gf.cross_section.CrossSectionSpec | None" = None,
    radius: float | None = None,
) -> tuple[object, ...]:
    return (component, port1, port2, cross_section, radius)


@mirrors("gdsfactory.routing.route_bundle")
def route_bundle(
    ports1: "list[gf.Port]",
    ports2: "list[gf.Port] | None" = None,
    *,
    separation: float = 0.0,
) -> tuple[object, ...]:
    return (ports1, ports2, separation)


@mirrors("gdsfactory.routing.route_bundle", pending=["on_collision"])
def route_bundle_pending(
    ports1: "list[gf.Port]",
    ports2: "list[gf.Port] | None" = None,
    *,
    separation: float = 0.0,
) -> tuple[object, ...]:
    return (ports1, ports2, separation)


@mirrors(
    "gdsfactory.routing.route_bundle",
    removed={"on_collision": "gdsfactory10 routes never collide"},
    review=["on_placer_error"],
)
def route_bundle_disposed(
    ports1: "list[gf.Port]",
    ports2: "list[gf.Port] | None" = None,
    *,
    separation: float = 0.0,
) -> tuple[object, ...]:
    return (ports1, ports2, separation)


def test_a_kwargs_pass_through_is_refused() -> None:
    with pytest.raises(TypeError, match="takes \\*\\*kwargs"):

        @mirrors("gdsfactory.cross_section.presets.strip")
        def strip(width: float = 0.5, **kwargs: object) -> float:
            return width


def test_unknown_gdsfactory_argument_warns_and_is_dropped() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = route_single("c", "p1", "p2", layer=(1, 0))
    assert result == ("c", "p1", "p2", None, None)
    assert len(caught) == 1
    warning = caught[0]
    assert issubclass(warning.category, GdsfDivergenceWarning)
    message = str(warning.message)
    assert "gdsfactory.routing.route_single" in message
    assert "`layer`" in message
    assert "try `cross_section` instead" in message


def test_undeclared_unknown_argument_still_warns() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        route_bundle([], on_collision="error")
    assert len(caught) == 1
    assert "`on_collision`" in str(caught[0].message)
    assert "use `" not in str(caught[0].message)


def test_declared_pending_argument_says_so() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        route_bundle_pending([], on_collision="error")
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "`on_collision`" in message
    assert "not implemented by gdsfactory10 yet" in message


def test_declared_removed_argument_quotes_the_reason() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        route_bundle_disposed([], on_collision="error")
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "`on_collision`" in message
    assert "gdsfactory10 has removed it: gdsfactory10 routes never collide" in message


def test_declared_review_argument_says_so() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        route_bundle_disposed([], on_placer_error="error")
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "`on_placer_error`" in message
    assert "gdsfactory10 has not decided whether to carry it" in message


def test_accepted_arguments_do_not_warn() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = route_single("c", "p1", "p2", cross_section="strip", radius=5)
    assert result == ("c", "p1", "p2", "strip", 5)
    assert caught == []


@mirrors(
    "gdsfactory.difftest.diff",
    removed={"sliver_tolerance": "not supported in gdsfactory10"},
)
def diff_with_kept_removed_param(
    ref_file: str | pathlib.Path,
    run_file: str | pathlib.Path,
    sliver_tolerance: int = 1,
) -> tuple[object, ...]:
    return (ref_file, run_file, sliver_tolerance)


def test_removed_argument_still_in_signature_warns_when_passed() -> None:
    # Omitting the removed parameter does not warn.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = diff_with_kept_removed_param("a.gds", "b.gds")
    assert result == ("a.gds", "b.gds", 1)
    assert caught == []

    # Passing it by keyword emits GdsfDivergenceWarning with the removal reason.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = diff_with_kept_removed_param("a.gds", "b.gds", sliver_tolerance=2)
    assert result == ("a.gds", "b.gds", 2)
    assert len(caught) == 1
    assert issubclass(caught[0].category, GdsfDivergenceWarning)
    assert "`sliver_tolerance`" in str(caught[0].message)
    assert "gdsfactory10 has removed it: not supported in gdsfactory10" in str(
        caught[0].message
    )

    # Passing it positionally also emits GdsfDivergenceWarning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = diff_with_kept_removed_param("a.gds", "b.gds", 3)
    assert result == ("a.gds", "b.gds", 3)
    assert len(caught) == 1
    assert issubclass(caught[0].category, GdsfDivergenceWarning)
    assert "`sliver_tolerance`" in str(caught[0].message)
    assert "gdsfactory10 has removed it: not supported in gdsfactory10" in str(
        caught[0].message
    )


def test_review_dict_type_divergence_and_annotated_markers() -> None:
    @mirrors(
        "gdsfactory.demo.fn",
        review={"legacy": "removed: replaced by Rust pipeline"},
        type_divergence={
            "x": "gdsfactory10 takes Instance instead of ComponentReference",
            "return": "gdsfactory10 returns list[Instance] instead of Route",
        },
        adds=("extra",),
    )
    def fn(
        x: Annotated[object, MirrorTypeDivergence("Instance vs ComponentReference")],
        extra: Annotated[bool, MirrorAdded] = False,
    ) -> Annotated[list, MirrorTypeDivergence("list[Instance] vs Route")]:
        return [x, extra]

    # type_divergence and adds do not warn when passed.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert fn("a", extra=True) == ["a", True]
    assert caught == []

    # review dict entry emits recommendation & reason when passed.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn("a", legacy=True)
    assert len(caught) == 1
    msg = str(caught[0].message)
    assert "gdsfactory10 has not decided whether to carry it" in msg
    assert "removed: replaced by Rust pipeline" in msg

    meta = fn.__gdsf_mirrors__
    assert meta["review"] == {"legacy": "removed: replaced by Rust pipeline"}
    assert meta["type_divergence"] == {
        "return": "gdsfactory10 returns list[Instance] instead of Route",
        "x": "gdsfactory10 takes Instance instead of ComponentReference",
    }
    # Annotated markers are frozen & hashable.
    markers = {
        MirrorAdded,
        MirrorPending,
        MirrorRemoved("x"),
        MirrorAlternative("y"),
        MirrorReview("removed", "z"),
        MirrorTypeDivergence("w"),
    }
    assert all(isinstance(m, MirrorCategory) for m in markers)


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("ok")
