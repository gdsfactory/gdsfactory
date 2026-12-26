"""A layer expression combines the shapes of its operands, as gdsfactory's."""

from __future__ import annotations

import pathlib

import gdsfactory as gf
import pytest
from gdsfactory.technology import DerivedLayer, LayerLevel, LayerStack, LogicalLayer
from gdsfactory.technology.layer_stack import get_component_with_derived_layers

A = LogicalLayer(layer=(1, 0))
B = LogicalLayer(layer=(2, 0))
OUT = LogicalLayer(layer=(9, 0))


def _component() -> gf.Component:
    """A square on layer 1 in a child cell, and one on layer 2 over its corner."""
    c = gf.Component()
    c << gf.components.rectangle(size=(10, 10), layer=(1, 0))
    c.add_polygon([(5, 5), (15, 5), (15, 15), (5, 15)], layer=(2, 0))
    c.add_port("p", center=(0, 5), width=1, orientation=180, layer=(1, 0))
    return c


def _stack(layer: LogicalLayer | DerivedLayer) -> LayerStack:
    return LayerStack(
        layers={"x": LayerLevel(layer=layer, derived_layer=OUT, thickness=2, zmin=0)}
    )


@pytest.mark.parametrize(
    ("layer", "area"),
    [
        (A & B, 25),
        (A | B, 175),
        (A ^ B, 150),
        (A - B, 75),
        (A & A, 100),
        ((A | B) - (A & B), 150),
        (A.sized(500), 121),
        (A.sized(-500), 81),
        ((A & B).sized(500), 36),
        ((A - B).sized((500, -500)), 75),
        ((A & B).sized(500) - B, 5.75),
    ],
    ids=[
        "and",
        "or",
        "xor",
        "not",
        "same",
        "nested",
        "grown",
        "shrunk",
        "grown-and",
        "opened",
        "sized-operand",
    ],
)
def test_the_operands_meet_on_any_layer(
    layer: LogicalLayer | DerivedLayer, area: float
) -> None:
    derived = get_component_with_derived_layers(_component(), _stack(layer))
    assert [tuple(pair) for pair in derived.layers()] == [(9, 0)]
    assert derived.area((9, 0)) == pytest.approx(area)
    assert derived.ports.names() == ["p"]


def test_a_layer_the_component_lacks_is_empty() -> None:
    c = gf.components.rectangle(size=(10, 10), layer=(1, 0))
    for layer, area in ((A | B, 100), (A - B, 100), (A & B, 0), (B - A, 0)):
        derived = get_component_with_derived_layers(c, _stack(layer))
        assert derived.area((9, 0)) == area


def test_a_plain_level_reads_child_cells_and_is_sized() -> None:
    for layer, area in ((A, 100), ((1, 0), 100), (A.sized(500), 121)):
        stack = LayerStack(layers={"x": LayerLevel(layer=layer, thickness=1, zmin=0)})
        assert get_component_with_derived_layers(_component(), stack).area(
            (1, 0)
        ) == pytest.approx(area)


def test_a_derived_level_needs_a_derived_layer() -> None:
    stack = LayerStack(layers={"x": LayerLevel(layer=A & B, thickness=1, zmin=0)})
    with pytest.raises(ValueError, match="'x': derived_layer is required"):
        get_component_with_derived_layers(_component(), stack)


def test_sizing_differs_in_x_and_y() -> None:
    with pytest.raises(ValueError, match="same offset in x and y"):
        A.sized(500, 200).get_shapes(_component())


def test_sizings_belong_to_the_value(tmp_path: pathlib.Path) -> None:
    sized = (A & B).sized(500)
    assert sized.sizings_xoffsets == [0, 500]
    assert sized != A & B
    assert A & B == DerivedLayer(layer1=A, layer2=B, operation="and")
    assert len({A & B, A & B, A | B, sized}) == 3
    stack = _stack(sized)
    assert "sizings_xoffsets=[0, 500]" in stack.to_source()
    stack.to_json(tmp_path / "stack.json")
    read = LayerStack.from_json(tmp_path / "stack.json")
    assert read.layers["x"].layer == sized


def test_the_3d_exports_evaluate_the_expression(tmp_path: pathlib.Path) -> None:
    trimesh = pytest.importorskip("trimesh")
    from gdsfactory.export.to_3d import to_3d
    from gdsfactory.export.to_stl import to_stl

    scene = to_3d(_component(), layer_stack=_stack(A - B))
    assert scene.geometry["x"].volume == pytest.approx(150)
    to_stl(_component(), tmp_path / "c.stl", layer_stack=_stack(A - B))
    (path,) = tmp_path.glob("*.stl")
    assert trimesh.load(path).volume == pytest.approx(150)
