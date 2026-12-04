from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest
from kfactory import kdb

import gdsfactory as gf
from gdsfactory.non_manhattan import (
    NonManhattanInstanceError,
    NonManhattanInstanceWarning,
    check_non_manhattan_instances,
    find_non_manhattan_instances,
)
from gdsfactory.write_cells import write_cells, write_cells_recursively


@pytest.fixture(autouse=True)
def _default_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs every test with the default setting, whatever the environment sets."""
    monkeypatch.setattr(gf.CONF, "on_non_manhattan_instance", "ignore")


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
    with pytest.warns(NonManhattanInstanceWarning, match="multiple of 90 degrees"):
        assert len(check_non_manhattan_instances(c, on_non_manhattan="warn")) == 2
    with pytest.raises(NonManhattanInstanceError):
        check_non_manhattan_instances(c, on_non_manhattan="error")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_non_manhattan_instances(c, on_non_manhattan="ignore") == []


def test_write_gds_is_silent_by_default(tmp_path: Path) -> None:
    field = gf.config.Config.model_fields["on_non_manhattan_instance"]
    assert field.default == "ignore"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _regular(30).write_gds(tmp_path / "default.gds")


def test_write_gds_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c = _regular(30)
    with pytest.warns(NonManhattanInstanceWarning, match="multiple of 90 degrees"):
        c.write_gds(tmp_path / "argument.gds", on_non_manhattan="warn")

    monkeypatch.setattr(gf.CONF, "on_non_manhattan_instance", "warn")
    with pytest.warns(NonManhattanInstanceWarning, match="multiple of 90 degrees"):
        c.write_gds(tmp_path / "warn.gds")

    monkeypatch.setattr(gf.CONF, "on_non_manhattan_instance", "error")
    with pytest.raises(NonManhattanInstanceError):
        c.write_gds(tmp_path / "error.gds")

    # the argument takes precedence over the setting
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c.write_gds(tmp_path / "ignore.gds", on_non_manhattan="ignore")


def test_write_checks(tmp_path: Path) -> None:
    """``write`` runs the check too, not only ``write_gds``."""
    with pytest.raises(NonManhattanInstanceError):
        _regular(30).write(tmp_path / "write.gds", on_non_manhattan="error")
    assert not (tmp_path / "write.gds").exists()


def test_all_angle_write_checks(tmp_path: Path) -> None:
    child = _regular(30)
    child.name = "non_manhattan_child_of_written_all_angle"
    c = gf.ComponentAllAngle()
    c << child
    with pytest.raises(NonManhattanInstanceError):
        c.write(tmp_path / "write.gds", on_non_manhattan="error")
    with pytest.raises(NonManhattanInstanceError):
        c.write_gds(tmp_path / "write_gds.gds", on_non_manhattan="error")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c.write_gds(tmp_path / "default.gds")


def test_warning_points_at_the_caller(tmp_path: Path) -> None:
    with pytest.warns(NonManhattanInstanceWarning) as record:
        _regular(30).write_gds(tmp_path / "caller.gds", on_non_manhattan="warn")
    assert [Path(w.filename).name for w in record] == [Path(__file__).name]


@pytest.mark.parametrize("writer", [write_cells, write_cells_recursively])
def test_write_cells_checks_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: Any
) -> None:
    """Splitting a GDS checks it once, not once per written cell."""
    gdspath = tmp_path / "split.gds"
    name = f"non_manhattan_split_{writer.__name__}"
    top = gf.Component(name)
    top << _regular(30)
    top << _regular(30)
    top.write_gds(gdspath)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        writer(gdspath, dirpath=tmp_path / "ignore")

    calls: list[str] = []
    check = gf.write_cells.check_non_manhattan_instances

    def counting_check(component: Any, **kwargs: Any) -> Any:
        calls.append(component.name)
        return check(component, **kwargs)

    monkeypatch.setattr(gf.write_cells, "check_non_manhattan_instances", counting_check)
    with pytest.warns(NonManhattanInstanceWarning) as record:
        gdspaths = writer(gdspath, dirpath=tmp_path / "warn", on_non_manhattan="warn")
    assert calls == [name]
    assert len(record) == 1
    assert name in gdspaths

    with pytest.raises(NonManhattanInstanceError):
        writer(gdspath, dirpath=tmp_path / "error", on_non_manhattan="error")


def test_write_gds_respects_cell_function_opt_out(tmp_path: Path) -> None:
    """Cells that opted out with check_instances are not reported on write."""
    c = gf.components.array_polar()
    assert find_non_manhattan_instances(c)
    assert find_non_manhattan_instances(c, skip_checked_cells=True) == []

    top = gf.Component()
    top << c
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c.write_gds(tmp_path / "array_polar.gds", on_non_manhattan="warn")
        top.write_gds(tmp_path / "top.gds", on_non_manhattan="warn")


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
    assert find_non_manhattan_instances(wrapped, skip_checked_cells=True) == []

    top = gf.Component()
    top << wrapped
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        top.write_gds(tmp_path / "top.gds", on_non_manhattan="warn")

    # still reported when the same cell is also placed outside a cell function
    top << gf.import_gds(gdspath)
    assert len(find_non_manhattan_instances(top, skip_checked_cells=True)) == 2


def test_write_gds_checks_cells_below_checked_cell_functions(
    tmp_path: Path,
) -> None:
    """A cell function only checks its direct instances, not an imported GDS."""
    gdspath = tmp_path / "imported_below_checked.gds"
    child = _regular(30)
    child.name = "non_manhattan_imported_below_checked"
    child.write_gds(gdspath)

    @gf.cell
    def checked_wrapper() -> gf.Component:
        c = gf.Component()
        c << gf.import_gds(gdspath)
        return c

    wrapped = checked_wrapper()
    assert len(find_non_manhattan_instances(wrapped, skip_checked_cells=True)) == 2

    top = gf.Component()
    top << wrapped
    with pytest.warns(NonManhattanInstanceWarning, match="2 instance"):
        top.write_gds(tmp_path / "top.gds", on_non_manhattan="warn")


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
        for name, c in {
            "manhattan": _regular(90),
            "all_angle": _all_angle(30),
            "all_angle_chain": _all_angle_chain(angle=30),
        }.items():
            c.write_gds(tmp_path / f"{name}.gds", on_non_manhattan="error")
