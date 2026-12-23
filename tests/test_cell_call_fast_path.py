"""Default-argument calls take the bound signature's prebuilt defaults."""

import pathlib

import gdsfactory as gf
import pytest


@pytest.fixture(autouse=True)
def _store(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))


def test_default_call_matches_explicit_keywords() -> None:
    @gf.cell
    def rect(width: float = 2, height: float = 1.5) -> gf.Component:
        c = gf.Component()
        c.add_polygon([(0, 0), (width, 0), (width, height), (0, height)], layer=(1, 0))
        return c

    default = rect()
    explicit = rect(width=2.0, height=1.5)
    assert default.key == explicit.key
    assert rect().key == default.key


def test_default_call_leaves_the_default_template_unchanged() -> None:
    @gf.cell
    def line(points: tuple[float, float] = (1, 2)) -> gf.Component:
        c = gf.Component()
        c.add_polygon([(0, 0), points, (0, 1)], layer=(1, 0))
        c.info["points"] = list(points)
        return c

    first = line()
    second = line()
    assert first.key == second.key
    explicit = line(points=[1.0, 2.0])  # ty: ignore[invalid-argument-type]
    assert list(explicit.info["points"]) == [1.0, 2.0]
    assert line().key == first.key
    assert list(first.info["points"]) == [1, 2]


def test_required_parameter_still_falls_back_to_signature_binding() -> None:
    @gf.cell
    def sized(width: float) -> gf.Component:
        c = gf.Component()
        c.add_polygon([(0, 0), (width, 0), (width, 1), (0, 1)], layer=(1, 0))
        return c

    with pytest.raises(TypeError, match="missing a required argument: 'width'"):
        sized()  # ty: ignore[missing-argument]
    assert sized(width=3.0).key == sized(3).key


def test_repeated_references_resolve_every_instance() -> None:
    @gf.cell
    def leaf(length: float = 2.0) -> gf.Component:
        c = gf.Component()
        c.add_polygon([(0, 0), (length, 0), (length, 1), (0, 1)], layer=(1, 0))
        c.add_port("o1", center=(0, 0), width=1, orientation=180, layer=(1, 0))
        return c

    @gf.cell
    def row() -> gf.Component:
        c = gf.Component()
        for index in range(4):
            c.add_ref(leaf(), x=index * 3, y=0)
        return c

    built = row()
    hit = row()
    assert hit.key == built.key
    assert len(list(hit.insts)) == 4
    for instance in hit.insts:
        assert instance.xsize == 2.0
        assert "o1" in [port.name for port in instance.ports]
