"""A realization cannot diverge from the geometry its key addresses."""

from pathlib import Path

import gdsfactory as gf
import pytest


@gf.cell
def _assembly(length: float = 4) -> gf.Component:
    c = gf.Component()
    ref = c.add_ref(gf.c.straight(length=length), name="track")
    c.add_ports(ref.ports)
    c.info["spec"] = {"widths": [1, 2]}
    return c


@pytest.mark.parametrize("access", ["fresh", "hit", "store"])
def test_published_value_is_read_only(access: str) -> None:
    length = {"fresh": 11, "hit": 12, "store": 13}[access]
    c = _assembly(length)
    if access == "hit":
        c = _assembly(length)
    if access == "store":
        session = gf._gdsf.current_session()
        assert session is not None
        loaded = session.load_component(c.cell_name())
        assert loaded is not None
        c = loaded
    key = c.key
    ref = c.insts["track"]
    spec = c.info["spec"]
    with pytest.raises(ValueError, match="copy"):
        c.add_rectangle((9, 0), 0, 0, 1, 1)
    with pytest.raises(ValueError, match="copy"):
        gf._gdsf.extrude(c, gf.cross_section.strip(), [(0, 5), (2, 5)], ports=None)
    with pytest.raises(ValueError, match="copy"):
        c.clear_ports()
    with pytest.raises(ValueError, match="copy"):
        c.flatten()
    with pytest.raises(ValueError, match="copy"):
        ref.move((7, 0))
    with pytest.raises(ValueError, match="copy"):
        ref.name = "changed"
    with pytest.raises(ValueError, match="copy"):
        del c.insts["track"]
    with pytest.raises(ValueError, match="copy"):
        spec["widths"] = [99]
    with pytest.raises(ValueError, match="copy"):
        c.info.clear()
    with pytest.raises(ValueError, match="copy"):
        c.key = 0
    assert c.key == key != 0
    assert c.info["spec"]["widths"][0] == 1
    assert c.area(layer=(9, 0)) == 0
    assert c.insts["track"].ports["o2"].x == length


@pytest.mark.parametrize("method", ["copy", "dup", "copy_anonymous"])
def test_detached_copy_exports_edits(tmp_path: Path, method: str) -> None:
    source = _assembly(16)
    work: gf.Component = getattr(source, method)()
    assert work.key == 0
    assert work.reference is None
    assert source.key in work.dependency_keys()
    assert work.function_name is None
    assert work.called_cells() == source.called_cells()
    assert len(work.ports) == len(source.ports) == 2
    work.name = "edited"
    work.insts["track"].move((1, 0))
    work.info["spec"]["widths"] = [99]
    assert work.info["spec"]["widths"] == [99]
    work.add_rectangle((9, 0), 0, 0, 2, 1)
    assert source.info["spec"]["widths"][0] == 1
    assert source.insts["track"].ports["o2"].x == 16
    pair = gf.Component()
    pair.add_ref(source)
    with pytest.warns(gf.GdsfDivergenceWarning, match="anonymous"):
        pair.add_ref(work, y=10)
    assert pair.dependency_keys().count(source.key) == 2
    dest = pair.write(tmp_path / "copies.gds")
    assert gf.Component.read(dest).area(layer=(9, 0)) == 2


def test_copy_of_cache_hit_has_editable_circuit() -> None:
    original = _assembly(18)
    hit = _assembly(18)
    for source in (original, hit):
        editable = source.dup()
        terminals = editable.get_netlist()["ports"]
        assert terminals == {"o1": "track,o1", "o2": "track,o2"}
        editable.add_ref(gf.c.straight(length=6), name="extra", y=10)
        editable.insts["track"].name = "line"
        netlist = editable.get_netlist()
        assert set(netlist["instances"]) == {"line", "extra"}
        assert netlist["instances"]["line"]["settings"]["length"] == 18
        assert netlist["ports"] == {"o1": "line,o1", "o2": "line,o2"}
        assert list(source.insts.keys()) == ["track"]


def test_views_obtained_while_building_do_not_bypass_publication(
    tmp_path: Path,
) -> None:
    gf.open_store(str(tmp_path / "views"))
    c = gf.Component()
    ref = c.add_ref(gf.c.straight())
    c.info["optical"] = {"mode": "TE"}
    nested = c.info["optical"]
    c.routes = {"pass": []}
    routes = c.routes
    _builders.append(c)
    result = _from_builder()
    assert result.key != 0
    with pytest.raises(ValueError, match="copy"):
        ref.move((2, 1))
    with pytest.raises(ValueError, match="copy"):
        nested["mode"] = "TM"
    assert result.info["optical"]["mode"] == "TE"
    routes["pass"].append("changed")
    assert result.routes == _from_builder().routes == {}


_builders: list[gf.Component] = []


@gf.cell
def _from_builder() -> gf.Component:
    return _builders[-1]


_children: list[gf.Component] = []


@gf.cell
def _wrapper() -> gf.Component:
    child = _assembly(14)
    _children.append(child)
    return child


def test_wrapper_does_not_rekey_its_child(tmp_path: Path) -> None:
    gf.open_store(str(tmp_path / "wrapper"))
    identity = _assembly(14).cell_name()
    result = _wrapper()
    child = _children[-1]
    assert result.cell_name() != identity
    assert child.cell_name() == identity
    assert result.called_cells() == child.called_cells()
