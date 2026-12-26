import pathlib

import gdsfactory as gf
import pytest
from gdsfactory.export.to_stl import to_stl
from gdsfactory.gpdk.layer_map import LAYER


def test_export_filepath() -> None:
    """Tests that a Component is exported into STL with a specified filepath prefix."""
    component = gf.c.pad()
    filepath = "test.stl"
    to_stl(component, filepath)
    filepath = "test_49_0.stl"
    assert pathlib.Path(filepath).exists()
    pathlib.Path(filepath).unlink()


# Tests that a Component is exported into STL with a specified layer stack.
def test_export_scale() -> None:
    component = gf.c.pad()
    filepath = "test.stl"
    to_stl(component, filepath, scale=2)
    filepath = "test_49_0.stl"
    assert pathlib.Path(filepath).exists()
    pathlib.Path(filepath).unlink()


# Tests that a Component is exported into STL with a specified excluded layer.
def test_export_exclude_layers() -> None:
    component = gf.c.pad(layer=LAYER.M3)
    filepath = "test.stl"
    exclude_layers = [LAYER.M3]
    with pytest.raises(ValueError):
        to_stl(component, filepath, exclude_layers=exclude_layers)
        filepath = "test_49_0.stl"
        assert not pathlib.Path(filepath).exists()


def test_export_derived_layer(tmp_path: pathlib.Path) -> None:
    """The core is WG minus the etches, and it is written from WG."""
    component = gf.components.straight_heater_metal(length=50)
    gf.export.to_stl(component, tmp_path / "heater.stl")
    core = (tmp_path / "heater_1_0.stl").read_text()
    vertices = [
        [float(v) for v in line.split()[1:]]
        for line in core.splitlines()
        if line.split()[0] == "vertex"
    ]
    assert min(z for _, _, z in vertices) == 0
    assert max(z for _, _, z in vertices) == 0.22
    assert (tmp_path / "heater_47_0.stl").exists()


def test_export_scale_applies_to_all_axes(tmp_path: pathlib.Path) -> None:
    """The pad is 20 x 10 um and spans z = 3.2 to 5.2 um before scaling."""
    component = gf.components.pad(size=(20, 10))
    gf.export.to_stl(component, tmp_path / "pad.stl", scale=10)
    vertices = [
        [float(v) for v in line.split()[1:]]
        for line in (tmp_path / "pad_49_0.stl").read_text().splitlines()
        if line.split()[0] == "vertex"
    ]
    axes = list(zip(*vertices))
    assert [min(axis) for axis in axes] == pytest.approx([-100, -50, 32])
    assert [max(axis) for axis in axes] == pytest.approx([100, 50, 52])
