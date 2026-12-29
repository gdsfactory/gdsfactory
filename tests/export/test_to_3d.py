import pathlib

import gdsfactory as gf
import pytest
import trimesh
from gdsfactory.export.to_3d import to_3d
from gdsfactory.gpdk.layer_map import LAYER
from gdsfactory.technology import (
    LayerLevel,
    LayerStack,
    LayerView,
    LayerViews,
    LogicalLayer,
)


def get_layer_stack() -> LayerStack:
    """Returns dummy LayerStack."""
    return LayerStack(
        layers=dict(
            substrate=LayerLevel(
                layer=LogicalLayer(layer=(1, 0)),
                thickness=1,
                zmin=0,
                material="si",
                mesh_order=99,
            )
        )
    )


def test_valid_component() -> None:
    c = gf.components.rectangle()
    scene = to_3d(c)
    assert isinstance(scene, trimesh.Scene)


def test_layer_views(tmp_path: pathlib.Path) -> None:
    """A level takes the color of its layer view and is left out if that is hidden."""
    c = gf.Component()
    for layer in (LAYER.WG, LAYER.SLAB90, LAYER.M1):
        c.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=layer)
    views = LayerViews(
        {
            "core": LayerView(layer=(1, 0), color="#f80"),
            "slab90": LayerView(layer=(3, 0), color="#0f0", visible=False),
            "metal1": LayerView(layer=(41, 0), color="red"),
        }
    )
    path = tmp_path / "views.yaml"
    views.to_yaml(path)
    for layer_views in (views, path):
        scene = to_3d(c, layer_views=layer_views)
        assert set(scene.geometry) == {"core", "metal1"}
        color = scene.geometry["core"].visual.face_colors[0].tolist()
        assert color == [255, 136, 0, 128]


def test_no_polygons_defined() -> None:
    """Tests that the function raises a ValueError if no polygons are defined in the layer_stack or layer_views."""
    c = gf.Component()
    with pytest.raises(ValueError):
        to_3d(c)


def test_exclude_layers() -> None:
    """Tests that the function correctly excludes layers specified in exclude_layers argument."""
    c = gf.components.rectangle(layer=LAYER.WG)
    with pytest.raises(ValueError):
        scene = to_3d(c, exclude_layers=(LAYER.WG,))
        assert len(scene.geometry) == 0, len(scene.geometry)


def test_invisible_layers() -> None:
    """Tests that the function correctly handles invisible layers."""
    c = gf.Component()
    c.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(2, 0))
    with pytest.raises(ValueError):
        scene = to_3d(c, layer_stack=get_layer_stack())
        assert len(scene.geometry) == 0, len(scene.geometry)


def test_missing_zmin_or_thickness() -> None:
    """Tests that the function correctly handles missing zmin or thickness values for a layer."""
    c = gf.components.rectangle(layer=LAYER.SLAB90)
    layer_stack = get_layer_stack()
    with pytest.raises(ValueError):
        to_3d(c, layer_stack=layer_stack)


def test_background_layer() -> None:
    """A background level fills the component bounding box."""
    c = gf.components.rectangle(size=(2, 3), layer=LAYER.SLAB90)
    layer_stack = LayerStack(
        layers={
            "background": LayerLevel(
                layer=LogicalLayer(layer=LAYER.WG),
                thickness=1,
                zmin=0,
                material="si",
                background=True,
            )
        }
    )

    scene = to_3d(c, layer_stack=layer_stack)

    assert scene.bounds.tolist() == [[0.0, 0.0, 0.0], [2.0, 3.0, 1.0]]


def test_background_layer_invisible_view() -> None:
    """A background level renders even if its layer view is not visible."""
    layer_views = gf.get_technology().layer_views
    assert layer_views is not None
    assert not layer_views.get_from_tuple(tuple(LAYER.WAFER)).visible

    c = gf.components.rectangle(size=(2, 3), layer=LAYER.SLAB90)
    layer_stack = LayerStack(
        layers={
            "substrate": LayerLevel(
                layer=LogicalLayer(layer=LAYER.WAFER),
                thickness=1,
                zmin=0,
                material="si",
                background=True,
            )
        }
    )

    scene = to_3d(c, layer_stack=layer_stack)

    assert scene.bounds.tolist() == [[0.0, 0.0, 0.0], [2.0, 3.0, 1.0]]


def test_background_layer_exclusions() -> None:
    """Background exclusions form full-depth etches."""
    c = gf.Component()
    c.add_polygon([(0, 0), (3, 0), (3, 3), (0, 3)], layer=LAYER.WG)
    c.add_polygon([(1, 0), (2, 0), (2, 3), (1, 3)], layer=LAYER.SLAB90)
    layer_stack = LayerStack(
        layers={
            "background": LayerLevel(
                layer=LogicalLayer(layer=LAYER.WG),
                thickness=1,
                zmin=0,
                material="si",
                background=True,
                background_exclude_layers=(LAYER.SLAB90,),
            )
        }
    )

    scene = to_3d(c, layer_stack=layer_stack)

    assert sum(mesh.volume for mesh in scene.geometry.values()) == 6.0
