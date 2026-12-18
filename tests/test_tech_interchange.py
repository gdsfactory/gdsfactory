"""The tech interchange: a project's views and stack as the files a host parses.

A layer stack and a set of layer views are **data** a project may keep in Python while a host reads gdsfactory's `layer_stack.json` and
`layer_properties.json`. These tests pin the two directions of
that handover, on a tech built here rather than on a project's files, so they
hold whether or not a project keeps the files at all.

The identity compared is **JSON-normalised**: `to_dict` keeps a `layer` as the
tuple it is and JSON writes it as a list, which is the shape the file has, not a
difference between the two.
"""

from __future__ import annotations

import json
import pathlib

from gdsfactory.technology.layer_stack import LayerLevel, LayerStack
from gdsfactory.technology.layer_views import LayerView, LayerViews


def _normalised(value: object) -> object:
    """A dict as JSON sees it: a tuple is a list, a `_LayerValue` is a pair."""
    return json.loads(json.dumps(value))


def _tech(tmp_path: pathlib.Path) -> tuple[LayerViews, LayerStack]:
    """A small tech: two views, one of them `color`-aliased, and one level."""
    views = LayerViews()
    views.add_layer_view("WG", (3, 0), color="#ff0000", hatch_pattern="dotted")
    views.add_layer_view("SLAB", (5, 0), frame_color="#00ff00", visible=False)
    views.layer_views["group"] = LayerView(
        name="group", layer=(1, 0), group_members={"inner": LayerView(layer=(7, 0))}
    )
    stack = LayerStack(
        layers={
            "core": LayerLevel(
                name="core",
                layer=(3, 0),
                thickness=0.22,
                zmin=0.15,
            )
        }
    )
    return views, stack


def test_the_views_round_trip_through_the_apps_file(tmp_path: pathlib.Path) -> None:
    """`to_json` writes what `from_json` reads: a host's `layer_properties.json`."""
    views, _ = _tech(tmp_path)
    views.to_json(tmp_path / "layer_properties.json")
    reloaded = LayerViews.from_json(tmp_path / "layer_properties.json")
    assert _normalised(reloaded.to_dict()) == _normalised(views.to_dict())


def test_the_constructor_reads_a_yaml_path(tmp_path: pathlib.Path) -> None:
    """`LayerViews(path)` reads the file, as gdsfactory 9 did — no `from_yaml`."""
    views, _ = _tech(tmp_path)
    views.to_yaml(tmp_path / "layers.yaml")
    reloaded = LayerViews(tmp_path / "layers.yaml")
    assert _normalised(reloaded.to_dict()) == _normalised(views.to_dict())


def test_the_constructor_reads_a_json_path(tmp_path: pathlib.Path) -> None:
    """A `.json` path is detected from the extension; a `str` works too."""
    views, _ = _tech(tmp_path)
    views.to_json(tmp_path / "layer_properties.json")
    reloaded = LayerViews(str(tmp_path / "layer_properties.json"))
    assert _normalised(reloaded.to_dict()) == _normalised(views.to_dict())


def test_the_constructor_reads_a_lyp_path(tmp_path: pathlib.Path) -> None:
    """A `.lyp` is KLayout XML, detected from the extension."""
    lyp = tmp_path / "layers.lyp"
    lyp.write_text(
        "<?xml version='1.0' encoding='utf-8'?>\n"
        "<layer-properties>\n"
        "  <properties>\n"
        "    <name>WG</name>\n"
        "    <source>3/0@1</source>\n"
        "  </properties>\n"
        "</layer-properties>\n"
    )
    views = LayerViews(lyp)
    assert views.layer_views["WG"].layer == (3, 0)


def test_the_constructor_detects_the_format_from_the_content(
    tmp_path: pathlib.Path,
) -> None:
    """No telltale extension: the content sniff decides (a `.lyp.yaml` is YAML)."""
    views, _ = _tech(tmp_path)
    views.to_yaml(tmp_path / "layers.lyp.yaml")
    reloaded = LayerViews(tmp_path / "layers.lyp.yaml")
    assert _normalised(reloaded.to_dict()) == _normalised(views.to_dict())


def test_the_constructor_still_takes_a_mapping() -> None:
    """A dict is still the mapping form, not a path."""
    views = LayerViews({"WG": LayerView(layer=(3, 0))})
    assert views.layer_views["WG"].layer == (3, 0)


def test_a_colour_is_carried_as_a_colour(tmp_path: pathlib.Path) -> None:
    """The `color` alias sets both colours and is not written back."""
    views, _ = _tech(tmp_path)
    views.to_json(tmp_path / "layer_properties.json")
    written = json.loads((tmp_path / "layer_properties.json").read_text())
    assert "color" not in written["layer_views"]["WG"]
    assert written["layer_views"]["WG"]["frame_color"] == "#ff0000"
    assert written["layer_views"]["WG"]["fill_color"] == "#ff0000"
    # A field at its default is left out, as gdsfactory leaves it out.
    assert "transparent" not in written["layer_views"]["WG"]
    assert written["layer_views"]["SLAB"]["visible"] is False


def test_a_group_member_survives_the_round_trip(tmp_path: pathlib.Path) -> None:
    """A view's own views are nested, not flattened."""
    views, _ = _tech(tmp_path)
    views.to_json(tmp_path / "layer_properties.json")
    reloaded = LayerViews.from_json(tmp_path / "layer_properties.json")
    inner = reloaded.layer_views["group"].group_members["inner"]
    assert inner.layer == (7, 0)


def test_a_named_layer_keeps_its_name(tmp_path: pathlib.Path) -> None:
    """A level that names its layer keeps the name across the interchange, and a
    declaration written back keeps it too.

    The map is where a name is defined, so flattening it to the pair it means
    today is exactly what a view or a level must not do.
    """
    from gdsfactory.technology.layer_map import LayerMap

    layer = LayerMap("named", WG=(3, 0))
    stack = LayerStack(
        layers={
            "core": LayerLevel(name="core", layer=layer.WG, thickness=0.22),
            "slab": LayerLevel(name="slab", layer=(2, 0), thickness=0.09),
        }
    )
    body = stack.to_dict()
    assert body["core"]["layer"] == "WG", "the name, not the pair it means today"
    assert body["slab"]["layer"] == [2, 0], "a plain pair stays a pair"
    reloaded = LayerStack.from_json(json.dumps({"layers": body}))
    assert reloaded.to_dict()["core"]["layer"] == "WG", "the name survives a read"
    # And the source the write path emits keeps it.
    assert "layer='WG'" in stack.to_source()
    assert "layer=(2, 0)" in stack.to_source()


def test_the_stack_source_round_trips() -> None:
    """`to_source` writes every field the model holds, so a `LayerLevel(...)`
    read back gives the stack the file said — `z_to_bias`, `name` and the rest,
    and a level that carried no name gains none.
    """
    from gdsfactory.technology.layer_stack import (
        DerivedLayer,
        LayerLevel,
        LayerStack,
        LogicalLayer,
    )

    stack = LayerStack.from_json(
        json.dumps(
            {
                "layers": {
                    "core": {"layer": [1, 0], "thickness": 0.22, "name": "core"},
                    "slab": {"layer": [2, 0], "thickness": 0.09},
                    "shallow_etch": {
                        "layer": {
                            "layer1": {"layer": [2, 6]},
                            "layer2": {"layer": [1, 0]},
                            "operation": "and",
                        },
                        "derived_layer": {"layer": [2, 0]},
                        "thickness": 0.07,
                        "material": "si",
                        "mesh_order": 1,
                    },
                    "undercut": {
                        "layer": [6, 0],
                        "thickness": -5.0,
                        "z_to_bias": [[0.0, 1.0], [0.0, -2.0]],
                    },
                }
            }
        )
    )
    namespace = {
        "LayerStack": LayerStack,
        "LayerLevel": LayerLevel,
        "LogicalLayer": LogicalLayer,
        "DerivedLayer": DerivedLayer,
    }
    reloaded = eval(stack.to_source(), namespace)  # our own output
    assert _normalised(reloaded.to_dict()) == _normalised(stack.to_dict())


def test_the_stack_round_trips_through_the_apps_file(tmp_path: pathlib.Path) -> None:
    """`to_json` wraps the levels under `layers`, which is what a host reads."""
    _, stack = _tech(tmp_path)
    stack.to_json(tmp_path / "layer_stack.json")
    written = json.loads((tmp_path / "layer_stack.json").read_text())
    assert list(written) == ["layers"]
    reloaded = LayerStack.from_json(tmp_path / "layer_stack.json")
    assert _normalised(reloaded.to_dict()) == _normalised(stack.to_dict())
    assert reloaded.layers["core"].thickness == 0.22


def test_the_class_form_is_the_same_map_as_the_value_form() -> None:
    """`class LAYER(LayerMap): ...` yields the value the call does."""
    from gdsfactory.technology.layer_map import LayerMap

    class LAYER(LayerMap):
        WG = (1, 0)
        RIB = (6, 0)
        _3D_X = (9, 0)  # an underscore name is a layer, not a dunder

    value = LayerMap("LAYER", WG=(1, 0), RIB=(6, 0), _3D_X=(9, 0))
    assert isinstance(LAYER, LayerMap)
    assert LAYER.name == value.name == "LAYER"
    assert LAYER.items() == value.items()
    assert LAYER.to_source() == value.to_source()
    assert tuple(LAYER.RIB) == (6, 0)
    assert LAYER.get_layer("RIB") == (6, 0)


def test_technology_edit_inserts_import_before_use(tmp_path: pathlib.Path) -> None:
    from gdsfactory.technology import source
    from gdsfactory.technology.layer_stack import LayerLevel, LayerStack

    module = tmp_path / "tech.py"
    module.write_text(
        "from gdsfactory.technology.layer_stack import LayerStack\n"
        "LAYER_STACK = LayerStack(layers={})\n"
        "from gdsfactory.gpdk.tech import TECH as BASE\n"
        "TECH = BASE.copy(layer_stack=LAYER_STACK)\n"
    )
    stack = LayerStack(layers={"WG": LayerLevel(layer=(1, 0), thickness=0.3)})
    source.write(module, "LAYER_STACK", stack, technology_field="layer_stack")
    namespace = {}
    exec(module.read_text(), namespace)
    assert namespace["TECH"].layer_stack.to_dict() == stack.to_dict()


def test_a_class_declaration_binds_and_writes_the_value_form(
    tmp_path: pathlib.Path,
) -> None:
    """A `ClassDef` is a binding, and an edit rewrites it as the call."""
    from gdsfactory.technology import source
    from gdsfactory.technology.layer_map import LayerMap

    module = tmp_path / "tech.py"
    module.write_text(
        "from gdsfactory.technology.layer_map import LayerMap\n\n"
        "class LAYER(LayerMap):\n"
        '    """doc"""\n'
        "    WG = (1, 0)\n"
    )
    assert source.binding_line(module, "LAYER") == 3
    assert source.assigns(module, "LAYER")

    class LAYER(LayerMap):
        WG = (3, 0)

    report = source.write(module, "LAYER", LAYER)
    assert report["replaced"] is not None
    assert "class LAYER" in report["replaced"]
    text = module.read_text()
    assert "class LAYER" not in text
    assert "LAYER = LayerMap(" in text
