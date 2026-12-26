"""A `.lyp` keeps its colours, patterns and groups, as in gdsfactory 9."""

from __future__ import annotations

import pathlib

import pytest
from gdsfactory.technology import LayerViews
from gdsfactory.technology.layer_map import lyp_to_dataclass

LYP = """<?xml version="1.0" encoding="utf-8"?>
<layer-properties>
 <properties>
  <frame-color>#ff0000</frame-color>
  <fill-color>#00ff00</fill-color>
  <frame-brightness>-16</frame-brightness>
  <fill-brightness>32</fill-brightness>
  <dither-pattern>I2</dither-pattern>
  <line-style>I1</line-style>
  <visible>false</visible>
  <transparent>true</transparent>
  <width>3</width>
  <name>M1 41/0</name>
  <source>41/0@1</source>
 </properties>
 <properties>
  <dither-pattern>C1</dither-pattern>
  <line-style>C0</line-style>
  <name/>
  <source>WG.CORE 1/0@1</source>
 </properties>
 <properties>
  <name>Doping</name>
  <source>*/*@*</source>
  <group-members>
   <fill-color>#0000ff</fill-color>
   <name>N 20/0</name>
   <source>20/0@1</source>
  </group-members>
 </properties>
 <properties>
  <name/>
  <source>7/0@1</source>
 </properties>
 <custom-dither-pattern>
  <pattern><line>*.</line><line>.*</line></pattern>
  <order>2</order>
  <name>checks</name>
 </custom-dither-pattern>
 <custom-dither-pattern>
  <pattern><line>**</line></pattern>
  <order>1</order>
  <name>bars</name>
 </custom-dither-pattern>
 <custom-line-style>
  <pattern>*..*</pattern>
  <order>1</order>
  <name>gaps</name>
 </custom-line-style>
</layer-properties>
"""


@pytest.fixture
def lyp(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "layers.lyp"
    path.write_text(LYP, encoding="utf-8")
    return path


def test_every_property_is_read(lyp: pathlib.Path) -> None:
    metal = LayerViews.from_lyp(lyp).layer_views["M1"]
    assert metal.layer == (41, 0)
    assert metal.layer_in_name
    assert (metal.frame_color, metal.fill_color) == ("#ff0000", "#00ff00")
    assert (metal.frame_brightness, metal.fill_brightness) == (-16, 32)
    assert (metal.hatch_pattern, metal.line_style) == ("dotted", "dotted")
    assert (metal.visible, metal.transparent, metal.width) == (False, True, 3)


def test_custom_patterns_go_by_file_order(lyp: pathlib.Path) -> None:
    views = LayerViews.from_lyp(lyp)
    core = views.layer_views["WGCORE"]
    assert core.layer == (1, 0)
    assert (core.hatch_pattern, core.line_style) == ("bars", "gaps")
    checks = views.custom_dither_patterns["checks"]
    assert checks == {"name": "checks", "order": 2, "custom_pattern": "*.\n.*"}
    assert views.custom_line_styles["gaps"]["custom_style"] == "*..*"


def test_groups_hold_their_members(lyp: pathlib.Path) -> None:
    views = LayerViews.from_lyp(lyp)
    assert set(views.layer_views.keys()) == {"M1", "WGCORE", "Doping"}
    doping = views.layer_views["Doping"]
    assert doping.layer is None
    assert doping.group_members["N"].layer == (20, 0)
    assert views.get_layer_views()["N"].fill_color == "#0000ff"
    assert "N" not in views.get_layer_views(exclude_groups=True)


def test_the_layer_map_is_python(lyp: pathlib.Path) -> None:
    script = lyp_to_dataclass(lyp)
    compile(script, "layers.py", "exec")
    for line in ("M1: Layer = (41, 0)", "N: Layer = (20, 0)", "WGCORE: Layer = (1, 0)"):
        assert line in script


def test_a_yaml_color_is_fill_and_frame(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "layers.yaml"
    path.write_text("LayerViews:\n  WG:\n    layer: [1, 0]\n    color: '#ff9d9d'\n")
    view = LayerViews.from_yaml(path).layer_views["WG"]
    assert (view.fill_color, view.frame_color) == ("#ff9d9d", "#ff9d9d")


def test_the_views_survive_yaml(lyp: pathlib.Path, tmp_path: pathlib.Path) -> None:
    views = LayerViews.from_lyp(lyp)
    views.to_yaml(tmp_path / "layers.yaml")
    assert LayerViews.from_yaml(tmp_path / "layers.yaml") == views
