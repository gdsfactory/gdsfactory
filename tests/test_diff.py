"""A foundry via array whose XOR must stay bounded in memory.

The MIMCAP contact vias a foundry GDS carries are comb-shaped boundaries that
retrace themselves, so they are not simple rings (GDS does not require simple
rings). A layer of several hundred of them, slightly clipped and overlapping,
used to make the per-layer union in `flatten`/`merge` blow up: one overlay over
the whole set grew past 10 GB and the process was killed. `merge` now unions
them as a balanced pairwise fold, so the XOR of an equal pair is empty in
bounded memory and time.

The fixture is the first 200 polygons of the 171/0 layer of Intel's
`mimcap_365umx181um`, translated by a constant (the self-intersections are
translation invariant) and written without parameterized names.
"""

import pathlib
import shutil
import tempfile

import pytest

import gdsfactory as gf

DATA = pathlib.Path(__file__).parent / "data" / "mimcap_vias.gds"


def test_xor_of_a_self_intersecting_via_array_is_empty() -> None:
    gf.open_store(str(pathlib.Path(tempfile.mkdtemp()) / "store.gdsf"))
    run = pathlib.Path(tempfile.mkdtemp()) / "mimcap_vias.gds"
    shutil.copy(DATA, run)

    result = gf.diff(DATA, run, xor=True)

    assert not result
    assert result.layers == []


def test_xor_metrics_measures_how_far_two_components_are_apart() -> None:
    """`difftest.xor_metrics` is the SDK's similarity row."""
    from gdsfactory.difftest import xor_metrics

    gf.open_store(tempfile.mkdtemp())
    a = gf.Component("xor_metrics_a")
    a.add_rectangle((1, 0), 0.0, 0.0, 10.0, 10.0)
    b = gf.Component("xor_metrics_b")
    b.add_rectangle((1, 0), 0.0, 0.0, 10.0, 9.99)

    same = xor_metrics(a, a)
    assert same["xor_area"] < 1e-9
    assert abs(same["iou"] - 1.0) < 1e-9
    assert same["xor_polygons"] == 0

    near = xor_metrics(a, b)
    assert abs(near["xor_area"] - 0.1) < 1e-6
    assert near["iou"] > 0.99
    assert [(m["layer"], m["datatype"]) for m in near["layers"]] == [(1, 0)]


def _wrapped(name: str, child: str, length: float = 10.0) -> gf.Component:
    """A top cell `name` placing one rectangle cell `child`."""
    inner = gf.Component(child)
    inner.add_rectangle((1, 0), 0.0, 0.0, length, 0.5)
    top = gf.Component(name)
    top << inner
    return top


def test_xor_compares_cell_names_only_when_asked() -> None:
    """Renamed cells with the same geometry differ only when names count."""
    from gdsfactory.difftest import xor

    gf.open_store(tempfile.mkdtemp())
    old = _wrapped("xor_names_old", "xor_names_child_old")
    new = _wrapped("xor_names_new", "xor_names_child_new")

    assert xor(old, new).name == "xor_empty"
    assert xor(old, new, ignore_cell_name_differences=True).name == "xor_empty"
    renamed = xor(old, new, test_name="names", ignore_cell_name_differences=False)
    assert renamed.name == "names_difftest"
    assert xor(old, old, ignore_cell_name_differences=False).name == "xor_empty"


def test_xor_sliver_and_label_options_do_not_change_the_result() -> None:
    """As in gdsfactory, they feed only its printed verdict, never the cell."""
    from gdsfactory.difftest import xor

    gf.open_store(tempfile.mkdtemp())
    old = _wrapped("xor_sliver_old", "xor_sliver_child_old")
    new = _wrapped("xor_sliver_new", "xor_sliver_child_new", length=10.001)

    for options in (
        {},
        {"ignore_sliver_differences": True, "sliver_tolerance": 5},
        {"ignore_label_differences": True},
    ):
        assert xor(old, new, test_name="sliver", **options).name == "sliver_difftest"
    assert xor(old, old, ignore_sliver_differences=True).name == "xor_empty"
    with pytest.raises(ValueError, match="sliver_tolerance"):
        xor(old, new, sliver_tolerance=-1)
