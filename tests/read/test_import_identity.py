"""A structure name is local to one layout, not a global geometry key."""

import importlib
from pathlib import Path

import gdsfactory as gf
import pytest


def _source(path: Path, root: str, width: int) -> None:
    # Independent tools routinely write the same leaf name into two files.
    # Remove the SDK's anonymous address from both STRNAME and SNAME by
    # substituting a fixed name of the same encoded length.
    tile = gf.Component("tile")
    tile.add_rectangle((3, 0), 0, 0, width, 1)
    top = gf.Component(root)
    with pytest.warns(gf.GdsfDivergenceWarning, match="anonymous"):
        top.add_ref(tile, columns=2, column_pitch=20)
    (address,) = top.called_cells()
    top.write_gds(path)
    data = path.read_bytes()
    assert data.count(address.encode()) == 2
    path.write_bytes(data.replace(address.encode(), b"tile".ljust(len(address), b"x")))


@pytest.mark.parametrize("ext", ["gds", "oas"])
def test_metadata_mode_separates_imports(tmp_path: Path, ext: str) -> None:
    path = tmp_path / f"source.{ext}"
    gf.c.straight().write(path)
    pair = gf.Component()
    pair.add_ref(gf.Component.read(path))
    with pytest.warns(UserWarning, match="geometry only"):
        pair.add_ref(gf.Component.read(path, with_metadata=False), y=5)
    assert len(set(pair.called_cells())) == 2
    assert [len(ref.ports) for ref in pair.insts] == [2, 0]


def test_top_selection_uses_the_same_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "single.gds"
    _source(path, "unit", 4)
    reader = importlib.import_module("gdsfactory.read.import_gds")
    read = reader.read_gds

    def read_once(filename: str) -> list[gf.Component]:
        cells = read(filename)
        # Reopening after top selection would observe a different layout.
        _source(path, "other", 9)
        return cells

    monkeypatch.setattr(reader, "read_gds", read_once)
    original = gf.import_gds(path)
    assert original.name == "unit"
    assert original.area(layer=(3, 0)) == 8


_calls: list[tuple[str, str]] = []


@gf.cell
def _pair(paths: tuple[str, str]) -> gf.Component:
    _calls.append(paths)
    c = gf.Component()
    for path in paths:
        child = gf.import_gds(path)
        c.add_ref(child, y=0 if child.name == "west" else 10)
    return c


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_same_named_arrays_remain_distinct(
    tmp_path: Path, reverse: bool, suffix: str
) -> None:
    west = tmp_path / "west.gds"
    east = tmp_path / "east.gds"
    _source(west, "west", 3)
    _source(east, "east", 7)
    paths = (str(east), str(west)) if reverse else (str(west), str(east))
    fresh = _pair(paths)
    hit = _pair(paths)
    assert fresh.called_cells() == hit.called_cells()
    assert [list(i.cell.insts.keys()) for i in fresh.insts] == [
        list(i.cell.insts.keys()) for i in hit.insts
    ]
    for c in (fresh, hit):
        assert {inst.cell.name for inst in c.insts} == {"west", "east"}
        assert sorted(inst.cell.cell_name() for inst in c.insts) == c.called_cells()
        assert all(
            name.startswith("gdsf.builtin.import_cell$") for name in c.called_cells()
        )
        assert c.area(layer=(3, 0)) == 20
        dest = c.write(tmp_path / f"combined.{suffix}")
        assert gf.Component.read(dest).area(layer=(3, 0)) == 20
        assert gf.Component.read(dest, "west").area(layer=(3, 0)) == 6
        assert gf.Component.read(dest, "east").area(layer=(3, 0)) == 14
        assert len(gf.read_gds(str(dest))) == 5
    assert _calls.count(paths) == 1


def test_replacing_one_file_updates_only_its_imports(tmp_path: Path) -> None:
    west, east = tmp_path / "west.gds", tmp_path / "east.gds"
    _source(west, "west", 3)
    _source(east, "east", 7)
    paths = (str(west), str(east))

    def keys(area: int) -> dict[str, int]:
        pair = _pair(paths)
        assert pair.area(layer=(3, 0)) == area
        return {inst.cell.name: inst.cell.key for inst in pair.insts}

    before = keys(20)
    assert keys(20) == before
    _source(east, "east", 9)
    after = keys(24)
    assert after["west"] == before["west"]
    assert after["east"] != before["east"]
    assert keys(24) == after
    assert _calls.count(paths) == 2


def test_rewrite_whole_file_keeps_one_copy_of_each_structure(tmp_path: Path) -> None:
    source = tmp_path / "source.gds"
    _source(source, "unit", 2)
    cells = gf.read_gds(str(source))
    dest = tmp_path / "complete.gds"
    gf.write_gds(cells, str(dest))
    restored = gf.read_gds(str(dest))
    assert sorted(c.cell_name() for c in restored) == sorted(
        c.cell_name() for c in cells
    )
    assert gf.import_gds(dest).area(layer=(3, 0)) == 4


def test_digest_not_path_separates_imports(tmp_path: Path) -> None:
    a, b = tmp_path / "a.gds", tmp_path / "b.gds"
    _source(a, "unit", 2)
    b.write_bytes(a.read_bytes())
    c = gf.Component()
    c.add_ref(gf.import_gds(a))
    c.add_ref(gf.import_gds(b), y=2)
    assert len(c.called_cells()) == 1
    _source(b, "unit", 5)
    c.add_ref(gf.import_gds(b), y=4)
    assert len(c.called_cells()) == 2
    dest = c.write(tmp_path / "units.oas")
    assert gf.Component.read(dest).area(layer=(3, 0)) == 18
    assert sorted(
        gf.Component.read(dest, f"unit${i}").area(layer=(3, 0)) for i in range(2)
    ) == [4, 10]


def test_edit_imported_root_keeps_original(tmp_path: Path) -> None:
    path = tmp_path / "unit.gds"
    _source(path, "unit", 4)
    one = gf.import_gds(path)
    two = gf.import_gds(path)
    two.add_rectangle((8, 0), 0, 0, 1, 1)
    pair = gf.Component()
    pair.add_ref(one)
    with pytest.warns(gf.GdsfDivergenceWarning, match="anonymous"):
        pair.add_ref(two, y=10)
    dest = pair.write_gds(tmp_path / "pair.gds")
    assert gf.Component.read(dest).area(layer=(8, 0)) == 1
    assert gf.Component.read(dest, "unit").area(layer=(8, 0)) == 0
