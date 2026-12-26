"""`to_svg` draws the layer stack's derived layers, as gdsfactory's."""

import pathlib
import re

import gdsfactory as gf
from gdsfactory.export.to_svg import to_svg
from gdsfactory.pdk import get_layer_stack
from gdsfactory.technology import LayerView, LayerViews
from gdsfactory.technology.layer_stack import get_component_with_derived_layers


def test_derived_layers_cover_plain_and_derived_levels() -> None:
    c = gf.c.grating_coupler_elliptical_trenches()
    derived = get_component_with_derived_layers(c, get_layer_stack())
    # `core` is WG minus the shallow etch, drawn on WG; the etch itself is
    # not a stack level of its own.
    assert [tuple(layer) for layer in derived.layers()] == [(1, 0)]


def test_to_svg_groups_by_stack_level(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "gc.svg"
    to_svg(gf.c.grating_coupler_elliptical_trenches(), filename=out)
    groups = re.findall(r'<g id="([^"]+)"', out.read_text())
    assert groups == ["layer001_datatype000"]


def test_to_svg_skips_layers_outside_the_stack(tmp_path: pathlib.Path) -> None:
    stack = get_layer_stack().filtered(["core"])
    c = gf.Component()
    c.add_polygon([(0, 0), (1, 0), (1, 1)], (1, 0))
    c.add_polygon([(0, 0), (2, 0), (2, 2)], (99, 0))
    out = tmp_path / "c.svg"
    to_svg(c, layer_stack=stack, filename=out)
    assert re.findall(r'<g id="([^"]+)"', out.read_text()) == ["layer001_datatype000"]


def test_to_svg_uses_layer_views(tmp_path: pathlib.Path) -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (1, 0), (1, 1)], (1, 0))
    out = tmp_path / "c.svg"
    views = LayerViews(
        layer_views={"core": LayerView(name="core", layer=(1, 0), color="#ff0000")}
    )
    to_svg(c, layer_views=views, filename=out)
    assert re.findall(r'fill="([^"]+)"', out.read_text()) == ["#ff0000"]

    hidden = LayerView(name="core", layer=(1, 0), color="#ff0000", visible=False)
    to_svg(c, layer_views=LayerViews(layer_views={"core": hidden}), filename=out)
    assert "<path" not in out.read_text()
