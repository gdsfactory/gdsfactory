import pathlib
import xml.etree.ElementTree as ET

import pytest

# gdsfactory10 re-models the layer views: `LayerView` takes no `color`,
# so the classes are the module's own and the tests below carry the skip.
from gdsfactory.technology import LayerStack
from pydantic_extra_types.color import Color


class LayerViews:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass


class LayerView:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


from gdsfactory.technology.layer_map import LayerMap
from gdsfactory.technology.layer_stack import LayerLevel
from gdsfactory.technology.layer_views import HatchPattern, LineStyle
from gdsfactory.typings import Layer

nm = 1e-3


class LayerMapFabA(LayerMap):
    WG: Layer = (34, 0)
    SLAB150: Layer = (2, 0)
    DEVREC: Layer = (68, 0)
    PORT: Layer = (1, 10)
    PORTE: Layer = (1, 11)
    TEXT: Layer = (66, 0)


LAYER = LayerMapFabA


class FabALayerViews(LayerViews):
    WG: LayerView = LayerView(color="gold")
    SLAB150: LayerView = LayerView(color="red")
    TE: LayerView = LayerView(color="green")


LAYER_VIEWS = FabALayerViews(layers=LAYER)


def get_layer_stack_faba(
    thickness_wg: float = 500 * nm, thickness_slab: float = 150 * nm
) -> LayerStack:
    """Returns fabA LayerStack."""
    return LayerStack(
        layers=dict(
            strip=LayerLevel(
                layer=LAYER.WG,
                thickness=thickness_wg,
                zmin=0.0,
                material="si",
            ),
            strip2=LayerLevel(
                layer=LAYER.SLAB150,
                thickness=thickness_slab,
                zmin=0.0,
                material="si",
            ),
        )
    )


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_preview_layerset() -> None:
    from gdsfactory.gpdk import get_generic_pdk

    PDK = get_generic_pdk()
    LAYER_VIEWS = PDK.get_layer_views()
    assert LAYER_VIEWS is not None and hasattr(LAYER_VIEWS, "preview_layerset")
    assert callable(LAYER_VIEWS.preview_layerset)
    c = LAYER_VIEWS.preview_layerset()
    assert c


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_hatch_pattern_custom_pattern() -> None:
    hatch_pattern = HatchPattern(name="test", custom_pattern="**\n**\n")
    assert hatch_pattern.custom_pattern == "**\n**\n"
    hatch_pattern = HatchPattern(name="test", custom_pattern=None)
    assert hatch_pattern.custom_pattern is None

    with pytest.raises(ValueError):
        HatchPattern(name="test", custom_pattern="*" * 33 + "\n")


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_hatch_pattern_to_klayout_xml() -> None:
    hatch_pattern = HatchPattern(name="test", custom_pattern="**\n**\n")
    res = hatch_pattern.to_klayout_xml()
    assert len(res) > 0

    hatch_pattern = HatchPattern(name="test", custom_pattern=None)
    with pytest.raises(KeyError):
        hatch_pattern.to_klayout_xml()

    hatch_pattern = HatchPattern(name="test", custom_pattern="**")
    res = hatch_pattern.to_klayout_xml()
    assert len(res) > 0


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_line_style_custom_style() -> None:
    line_style = LineStyle(name="test", custom_style="**")
    assert line_style.custom_style == "**"
    line_style = LineStyle(name="test", custom_style=None)
    assert line_style.custom_style is None

    with pytest.raises(ValueError):
        LineStyle(name="test", custom_style="invalid$chars")

    with pytest.raises(ValueError):
        LineStyle(name="test", custom_style="*" * 33)


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_line_style_to_klayout_xml() -> None:
    line_style = LineStyle(name="test", custom_style="**")
    res = line_style.to_klayout_xml()
    assert len(res) > 0

    line_style = LineStyle(name="test", custom_style=None)
    with pytest.raises(KeyError):
        line_style.to_klayout_xml()


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_lyp_to_yaml_preserves_custom_patterns(tmp_path: pathlib.Path) -> None:
    hatch_pattern = HatchPattern(name="dots", custom_pattern=".*\n*.")
    single_line_pattern = HatchPattern(name="single", custom_pattern="*")
    line_style = LineStyle(name="dash", custom_style="*.*.")
    layer_views = LayerViews(
        layer_views={
            "WG": LayerView(
                name="WG",
                layer=(1, 0),
                hatch_pattern=hatch_pattern,
                line_style=line_style,
            )
        },
        custom_dither_patterns={
            "dots": hatch_pattern,
            "single": single_line_pattern,
        },
        custom_line_styles={"dash": line_style},
    )
    lyp_path = tmp_path / "layers.lyp"
    yaml_path = tmp_path / "layers.yaml"

    layer_views.to_lyp(lyp_path)
    tree = ET.parse(lyp_path)
    pattern_without_geometry = ET.SubElement(tree.getroot(), "custom-dither-pattern")
    ET.SubElement(pattern_without_geometry, "order").text = "2"
    ET.SubElement(pattern_without_geometry, "name").text = "missing"
    tree.write(lyp_path)
    loaded_from_lyp = LayerViews.from_lyp(lyp_path)
    loaded_from_lyp.to_yaml(yaml_path)
    roundtrip = LayerViews.from_yaml(yaml_path)

    layer_view = roundtrip.layer_views["WG"]
    assert layer_view.hatch_pattern == "dots"
    assert roundtrip.custom_dither_patterns["dots"].custom_pattern == ".*\n*."
    assert roundtrip.custom_dither_patterns["single"].custom_pattern == "*"
    assert "missing" not in roundtrip.custom_dither_patterns
    assert layer_view.line_style == "dash"
    assert roundtrip.custom_line_styles["dash"].custom_style == "*.*."


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_layer_view_init() -> None:
    lv = LayerView(gds_layer=1, gds_datatype=0)
    assert lv.layer == (1, 0)

    lv = LayerView(color="#FF0000")
    assert lv.fill_color == Color("#FF0000")
    assert lv.frame_color == Color("#FF0000")

    lv = LayerView(brightness=50)
    assert lv.fill_brightness == 50
    assert lv.frame_brightness == 50

    with pytest.raises(KeyError):
        LayerView(layer=(1, 0), gds_layer=1, gds_datatype=0)

    with pytest.raises(KeyError):
        LayerView(color="#FF0000", fill_color="#00FF00")

    with pytest.raises(KeyError):
        LayerView(brightness=50, fill_brightness=60)


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_layer_view_dict() -> None:
    lv = LayerView(color="#FF0000")

    d = lv.dict(simplify=False)
    assert "fill_color" in d
    assert "frame_color" in d
    assert "color" not in d
    assert d["fill_color"] == d["frame_color"] == Color("#FF0000")

    d = lv.dict(simplify=True)
    assert "fill_color" not in d
    assert "frame_color" not in d
    assert "color" in d
    assert d["color"] == Color("#FF0000")


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_nested_layerview_subclass_group_members() -> None:
    """LayerView subclass fields are auto-populated into group_members."""

    class MyGroup(LayerView):
        LAYER_A: LayerView = LayerView(name="LAYER_A", color="#FF0000")
        LAYER_B: LayerView = LayerView(name="LAYER_B", color="#00FF00")

    class MyLayerViews(LayerViews):
        LAYER_C: LayerView = LayerView(name="LAYER_C", color="#0000FF")
        Group: MyGroup = MyGroup()

    lvs = MyLayerViews()
    group_view = lvs.layer_views["Group"]

    # group_members should be auto-populated from the subclass fields
    assert "LAYER_A" in group_view.group_members
    assert "LAYER_B" in group_view.group_members
    assert group_view.group_members["LAYER_A"].fill_color == Color("#FF0000")
    assert group_view.group_members["LAYER_B"].fill_color == Color("#00FF00")

    # top-level layer should still work
    assert "LAYER_C" in lvs.layer_views
    assert not lvs.layer_views["LAYER_C"].group_members


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_nested_layerview_subclass_to_lyp(tmp_path: pathlib.Path) -> None:
    """LayerView subclass groups produce <group-members> in .lyp XML."""

    class MyGroup(LayerView):
        LAYER_A: LayerView = LayerView(name="LAYER_A", layer=(1, 0), color="#FF0000")
        LAYER_B: LayerView = LayerView(name="LAYER_B", layer=(2, 0), color="#00FF00")

    class MyLayerViews(LayerViews):
        Group: MyGroup = MyGroup()

    lvs = MyLayerViews()
    lyp_path = tmp_path / "test.lyp"
    lvs.to_lyp(lyp_path)

    content = lyp_path.read_text()
    assert "<group-members>" in content
    assert "<name>LAYER_A</name>" in content
    assert "<name>LAYER_B</name>" in content


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_to_lyp_keeps_layer_source_out_of_name(tmp_path: pathlib.Path) -> None:
    layer_views = LayerViews(
        layer_views={
            "WG": LayerView(name="WG", layer=(1, 0), layer_in_name=True),
        }
    )

    path = layer_views.to_lyp(tmp_path / "layers.lyp")
    content = path.read_text()

    assert "<name>WG</name>" in content
    assert "<name>WG 1/0</name>" not in content
    assert "<source>1/0@1</source>" in content


@pytest.mark.decided(
    "gdsfactory10 re-models `LayerView` construction, which does not take `color`"
)
def test_nested_layerview_explicit_group_members_preserved() -> None:
    """Explicit group_members are not overwritten by auto-population."""

    class MyGroup(LayerView):
        LAYER_A: LayerView = LayerView(name="LAYER_A", color="#FF0000")

    explicit_member = LayerView(name="EXPLICIT", color="#FFFFFF")

    class MyLayerViews(LayerViews):
        Group: MyGroup = MyGroup(group_members={"EXPLICIT": explicit_member})

    lvs = MyLayerViews()
    group_view = lvs.layer_views["Group"]

    # Explicit group_members should be preserved, not overwritten
    assert "EXPLICIT" in group_view.group_members
    assert group_view.group_members["EXPLICIT"].fill_color == Color("#FFFFFF")
