from __future__ import annotations

import warnings
from pathlib import Path

import pytest
from kfactory import kdb

import gdsfactory as gf
from gdsfactory.non_manhattan import (
    NonManhattanInstanceError,
    check_non_manhattan_instances,
    find_non_manhattan_instances,
)


def _regular(angle: float) -> gf.Component:
    """Returns bend + straight + bend built with regular instances."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bend = gf.components.bend_euler(angle=angle)
    c = gf.Component()
    b1 = c << bend
    s = c << gf.components.straight(length=10)
    b2 = c << bend
    s.connect("o1", b1.ports["o2"])
    b2.connect("o1", s.ports["o2"])
    return c


@gf.vcell
def _all_angle_chain(angle: float = 30) -> gf.ComponentAllAngle:
    c = gf.ComponentAllAngle()
    b1 = c << gf.c.bend_euler_all_angle(angle=angle)
    s = c << gf.c.straight_all_angle(length=10)
    b2 = c << gf.c.bend_euler_all_angle(angle=angle)
    s.connect("o1", b1.ports["o2"])
    b2.connect("o1", s.ports["o2"])
    return c


def _all_angle(angle: float) -> gf.Component:
    """Returns bend + straight + bend built as an all-angle cell."""
    c = gf.Component()
    c.add_ref_off_grid(_all_angle_chain(angle=angle))
    return c


def test_manhattan_instances_are_not_reported() -> None:
    assert find_non_manhattan_instances(_regular(90)) == []


@pytest.mark.parametrize("angle", [30, 17.3])
def test_find_non_manhattan_instances(angle: float) -> None:
    found = find_non_manhattan_instances(_regular(angle))
    assert len(found) == 2
    assert found[0].orientation == pytest.approx(angle)
    assert sum(inst.notches or 0 for inst in found) > 0


def test_find_skips_notch_measurement() -> None:
    found = find_non_manhattan_instances(_regular(30), notch_threshold=None)
    assert [inst.notches for inst in found] == [None, None]


def test_find_is_recursive() -> None:
    child = _regular(30)
    child.name = "non_manhattan_child"
    c = gf.Component()
    c << child
    assert len(find_non_manhattan_instances(c)) == 2
    assert find_non_manhattan_instances(c, recursive=False) == []


@pytest.mark.parametrize("angle", [30, 17.3])
def test_all_angle_cells_are_not_reported(angle: float) -> None:
    c = _all_angle(angle)
    c.insert_vinsts()
    assert find_non_manhattan_instances(c) == []


def test_all_angle_component_is_traversed() -> None:
    assert find_non_manhattan_instances(_all_angle_chain(angle=30)) == []

    child = _regular(30)
    child.name = "non_manhattan_child_of_all_angle"
    c = gf.ComponentAllAngle()
    c << child
    assert len(find_non_manhattan_instances(c)) == 2
    assert find_non_manhattan_instances(c, recursive=False) == []

    top = gf.Component()
    top.add_ref_off_grid(c)
    assert len(find_non_manhattan_instances(top)) == 2


def test_check_warns_raises_or_ignores() -> None:
    c = _regular(30)
    with pytest.warns(UserWarning, match="multiple of 90 degrees"):
        assert len(check_non_manhattan_instances(c, on_non_manhattan="warn")) == 2
    with pytest.raises(NonManhattanInstanceError):
        check_non_manhattan_instances(c, on_non_manhattan="error")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_non_manhattan_instances(c, on_non_manhattan="ignore") == []


def test_write_gds_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = _regular(30)
    with pytest.warns(UserWarning, match="multiple of 90 degrees"):
        c.write_gds(tmp_path / "warn.gds")

    monkeypatch.setattr(gf.CONF, "on_non_manhattan_instance", "error")
    with pytest.raises(NonManhattanInstanceError):
        c.write_gds(tmp_path / "error.gds")

    monkeypatch.setattr(gf.CONF, "on_non_manhattan_instance", "ignore")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c.write_gds(tmp_path / "ignore.gds")


def test_write_gds_respects_cell_function_opt_out(tmp_path: Path) -> None:
    """Cells that opted out with check_instances are not reported on write."""
    c = gf.components.array_polar()
    assert find_non_manhattan_instances(c)
    assert find_non_manhattan_instances(c, skip_cell_functions=True) == []

    top = gf.Component()
    top << c
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c.write_gds(tmp_path / "array_polar.gds")
        top.write_gds(tmp_path / "top.gds")


def test_write_gds_skips_cells_below_cell_functions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An imported GDS inside a cell function is covered by its opt-out."""
    gdspath = tmp_path / "imported.gds"
    child = _regular(30)
    child.name = "non_manhattan_imported"
    with monkeypatch.context() as m:
        m.setattr(gf.CONF, "on_non_manhattan_instance", "ignore")
        child.write_gds(gdspath)

    @gf.cell(check_instances=False)
    def wrapper() -> gf.Component:
        c = gf.Component()
        c << gf.import_gds(gdspath)
        return c

    wrapped = wrapper()
    assert len(find_non_manhattan_instances(wrapped)) == 2
    assert find_non_manhattan_instances(wrapped, skip_cell_functions=True) == []

    top = gf.Component()
    top << wrapped
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        top.write_gds(tmp_path / "top.gds")

    # still reported when the same cell is also placed outside a cell function
    top << gf.import_gds(gdspath)
    assert len(find_non_manhattan_instances(top, skip_cell_functions=True)) == 2


def test_magnified_instances_are_described() -> None:
    c = gf.Component()
    ref = c << gf.components.straight()
    ref.dcplx_trans = kdb.DCplxTrans(2, 0, False, 0, 0)
    (found,) = find_non_manhattan_instances(c, notch_threshold=None)
    assert found.orientation == 0
    assert found.magnification == 2
    assert str(found).endswith("at 0 deg, magnification 2")
    with pytest.warns(UserWarning, match="or that are magnified"):
        check_non_manhattan_instances(c, on_non_manhattan="warn")


def test_write_gds_is_silent_for_clean_layouts(tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _regular(90).write_gds(tmp_path / "manhattan.gds")
        _all_angle(30).write_gds(tmp_path / "all_angle.gds")
        _all_angle_chain(angle=30).write_gds(tmp_path / "all_angle_chain.gds")
