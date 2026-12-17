"""Export names must be unique after every transformation."""

import re
from pathlib import Path

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_bounded_hierarchy_names(tmp_path: Path, suffix: str) -> None:
    c = gf.c.mzi(delta_length=17)
    identity = c.cell_name()
    dest = c.write(tmp_path / f"chip.{suffix}", max_name_length=32)
    names = {cell.cell_name() for cell in gf.read_gds(str(dest))}
    assert all(re.fullmatch("[A-Za-z0-9_]{1,32}", name) for name in names)
    assert c.cell_name() == identity
    assert gf.Component.read(dest).area(layer=(1, 0)) == c.area(layer=(1, 0))


@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_collision_policy_after_cleaning(tmp_path: Path, suffix: str) -> None:
    cells = []
    for width, name in enumerate(("a.b", "a_b", "a_b_0", "ok", "prefix" * 20), 1):
        c = gf.Component(name)
        c.add_rectangle((1, 0), 0, 0, width, 1)
        cells.append(c)
    dest = tmp_path / f"shapes.{suffix}"
    write = gf.write_gds if suffix == "gds" else gf.write_oas
    dest.write_bytes(b"original")
    with pytest.raises(ValueError, match="collision.*a_b"):
        write(cells, str(dest), max_name_length=16, on_name_collision="error")
    assert dest.read_bytes() == b"original"
    results = []
    for order in (cells, cells[::-1]):
        write(order, str(dest), max_name_length=16)
        results.append(
            {
                cell.cell_name(): cell.area(layer=(1, 0))
                for cell in gf.read_gds(str(dest))
            }
        )
    assert results[0] == results[1]
    assert sorted(results[0].values()) == [1, 2, 3, 4, 5]
    assert results[0]["a_b_0"] == 3
    assert results[0]["ok"] == 4
    assert all(re.fullmatch("[A-Za-z0-9_]{1,16}", name) for name in results[0])


@pytest.mark.parametrize("suffix", ["gds", "oas"])
@pytest.mark.parametrize("metadata", [False, True])
def test_imported_names_reserve_literal_suffixes(
    tmp_path: Path, suffix: str, metadata: bool
) -> None:
    top = gf.Component("assembly")
    for i, name in enumerate(("tile", "tile", "tile$0"), start=1):
        tile = gf.Component(name)
        tile.add_rectangle((1, 0), 0, 0, i, 1)
        tile.add_port("o1", center=(0, 0.5), width=0.5, angle=180, layer=(1, 0))
        path = tile.write(tmp_path / f"source{i}.gds")
        top.add_ref(gf.import_gds(path), y=2 * i)
    dest = top.write(tmp_path / f"assembly.{suffix}", with_metadata=metadata)
    restored = gf.Component.read(dest)
    assert restored.area(layer=(1, 0)) == 6
    cells = {c.cell_name(): c for c in gf.read_gds(str(dest))}
    assert set(cells) == {"assembly", "tile$0", "tile$1", "tile$2"}
    assert cells["tile$0"].area(layer=(1, 0)) == 3
    for name in ("tile$0", "tile$1", "tile$2"):
        ports = cells[name].ports
        assert len(ports) == int(metadata)
        if metadata:
            assert ports["o1"].width == 0.5
            assert ports["o1"].layer == (1, 0)


def test_geometry_only_export_has_no_reserved_metadata_structure(
    tmp_path: Path,
) -> None:
    c = gf.c.straight()
    direct = tmp_path / "direct.gds"
    gf.write_gds([c], str(direct), max_name_length=32, with_metadata=False)
    assert b"$$$CONTEXT_INFO$$$" not in direct.read_bytes()
    bare = c.write(tmp_path / "bare.gds", max_name_length=32, with_metadata=False)
    assert b"$$$CONTEXT_INFO$$$" not in bare.read_bytes()
    assert len(gf.Component.read(bare).ports) == 0
    full = c.write(tmp_path / "full.gds", max_name_length=32)
    assert len(gf.Component.read(full).ports) == 2


def test_reject_invalid_policy_before_writing(tmp_path: Path) -> None:
    dest = tmp_path / "invalid.gds"
    c = gf.Component()
    with pytest.raises(ValueError, match="max_name_length"):
        c.write(dest, max_name_length=4)
    with pytest.raises(ValueError, match="on_name_collision"):
        c.write(dest, on_name_collision="ignore")
    assert not dest.exists()
