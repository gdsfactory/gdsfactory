"""`to_svg` draws the layer stack's derived layers, as gdsfactory's."""

import pathlib
import re

import gdsfactory as gf
import pytest
from gdsfactory.export.to_svg import to_svg
from gdsfactory.pdk import get_layer_stack
from gdsfactory.technology.layer_stack import get_component_with_derived_layers


def test_derived_layers_cover_plain_and_derived_levels() -> None:
    c = gf.c.grating_coupler_elliptical_trenches()
    derived = get_component_with_derived_layers(c, get_layer_stack())
    # `core` is WG minus the shallow etch, drawn on WG, and `shallow_etch` is
    # where the two overlap, drawn on SLAB150.
    assert sorted(tuple(layer) for layer in derived.layers()) == [(1, 0), (2, 0)]
    assert derived.area((1, 0)) + derived.area((2, 0)) == pytest.approx(
        c.area((1, 0)), abs=0.1
    )


def test_to_svg_groups_by_stack_level(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "gc.svg"
    to_svg(gf.c.grating_coupler_elliptical_trenches(), filename=out)
    groups = re.findall(r'<g id="([^"]+)"', out.read_text())
    assert groups == ["layer001_datatype000", "layer002_datatype000"]


def test_to_svg_skips_layers_outside_the_stack(tmp_path: pathlib.Path) -> None:
    stack = get_layer_stack().filtered(["core"])
    c = gf.Component()
    c.add_polygon([(0, 0), (1, 0), (1, 1)], (1, 0))
    c.add_polygon([(0, 0), (2, 0), (2, 2)], (99, 0))
    out = tmp_path / "c.svg"
    to_svg(c, layer_stack=stack, filename=out)
    assert re.findall(r'<g id="([^"]+)"', out.read_text()) == ["layer001_datatype000"]
