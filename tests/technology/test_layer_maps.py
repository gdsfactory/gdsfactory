"""The maps of a layer stack and of layer views work as dicts."""

from __future__ import annotations

import gdsfactory as gf
from gdsfactory.pdk import get_layer_stack
from gdsfactory.technology import LayerLevel, LayerStack, LayerViews, LogicalLayer


def test_the_maps_iterate_over_their_names() -> None:
    stack = get_layer_stack()
    assert list(stack.layers) == list(stack) == list(stack.layers.keys())
    views = gf.get_technology().layer_views
    assert isinstance(views, LayerViews)
    assert list(views.layer_views) == list(views.layer_views.keys())


def test_layer_names_go_by_layer() -> None:
    a, b = LogicalLayer(layer="WG"), LogicalLayer(layer=(2, 0))
    levels = {
        "core": LayerLevel(layer=a, thickness=1, zmin=0),
        "etch": LayerLevel(layer=b, thickness=1, zmin=0),
        "upper": LayerLevel(layer=a, thickness=1, zmin=1),
    }
    names = LayerStack(layers=levels).get_layer_to_layername()
    assert names == {a: ["core", "upper"], b: ["etch"]}


def test_bounds_are_sorted() -> None:
    assert LayerLevel(layer=(1, 0), thickness=-1, zmin=2).bounds == (1, 2)


def test_levels_compare_by_value() -> None:
    level = LayerLevel(layer=(1, 0), thickness=1, zmin=0)
    assert level == LayerLevel(layer=(1, 0), thickness=1, zmin=0)
    assert level != LayerLevel(layer=(1, 0), thickness=2, zmin=0)
