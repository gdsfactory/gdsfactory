"""A nested factory must not replace the build's namespace."""

import subprocess
import sys
from pathlib import Path

import pytest


def run(root: Path, program: str) -> None:
    subprocess.run([sys.executable, "-c", program], cwd=root, check=True)


def test_text_default_and_explicit_name_have_the_same_owner(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="labels"\n')
    (tmp_path / "labels.py").write_text("""
import inspect
import gdsfactory as gf

@gf.cell
def text_rectangular(text="abc", size=10., justify="left", layer=(1, 0)):
    c = gf.Component()
    c.add_rectangle((8,0), 0,0,1,1)
    return c

@gf.cell
def label(mode="default"):
    sdk = gf.c.text_rectangular_multi_layer
    args = dict(text="a", layers=((1,0),))
    if mode == "forward":
        bound = inspect.signature(sdk).bind(**args)
        bound.apply_defaults()
        args = bound.arguments
    elif mode == "name":
        args["text_factory"] = "text_rectangular"
    elif mode == "dict":
        args["text_factory"] = {"function": "text_rectangular"}
    elif mode == "pinned":
        args["text_factory"] = gf.c.text_rectangular
    c = gf.Component()
    c << sdk(**args)
    return c
""")
    run(
        tmp_path,
        """
import gdsfactory as gf
gf.open_store("store")
import labels
def marked(c):
    return (8,0) in c.get_polygons_points(by="tuple")
for mode in ("name", "forward", "default", "dict", "pinned"):
    assert marked(labels.label(mode)) == (mode != "pinned"), mode
assert not marked(gf.c.text_rectangular_multi_layer(text="a", layers=((1,0),)))
""",
    )


@pytest.mark.parametrize(
    "kind",
    [
        "cell",
        "profile",
        "materializer",
        "model",
        "cell_ref",
        "profile_ref",
        "registry",
        "pdk",
    ],
)
def test_transitive_binding_follows_the_build_not_the_helper(
    tmp_path: Path, kind: str
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="demo"\n')
    for module, width in [("alpha", 3), ("beta", 7), ("shared", 11)]:
        (tmp_path / f"{module}.py").write_text(f"""
import gdsfactory as gf
from gdsfactory.technology import LayerMap
TECH = gf.Technology(layers=LayerMap("{module}",WG=(1,0)))

@gf.cell
def tile():
    c = gf.Component()
    c.add_rectangle((1,0),0,0,{width},1)
    return c

@gf.xsection
def rail():
    return gf.CrossSection("rail", [((1,0),0,{width})])

@gf.materializer
def lay(c, spines):
    return []

@gf.model(engine="demo")
def signal():
    return {width}

@gf.cell
def top(kind="cell"):
    import shared
    return shared.parent(kind)
""")
    with (tmp_path / "shared.py").open("a") as file:
        file.write("""
@gf.cell
def parent(kind="cell"):
    return nested(kind)

calls = []

@gf.cell
def nested(kind="cell"):
    calls.append(kind)
    from gdsfactory._materializer import _resolve_materializer
    from gdsfactory._model import lookup
    if kind == "cell":
        return gf.get_component("tile")
    if kind == "cell_ref":
        return gf._rehydrate({"kind": "cell", "definition": "tile", "params": {}})
    if kind == "profile_ref":
        width = gf._rehydrate({"kind":"cross_section","definition":"rail","params":{}}).width
    elif kind == "profile":
        width = gf.get_cross_section("rail").width
    elif kind == "registry":
        width = gf.cross_section.cross_sections["rail"]().width
    elif kind == "pdk":
        return gf.get_cell("tile")()
    elif kind == "materializer":
        fn = _resolve_materializer("lay")
        width = {"alpha":3,"beta":7,"shared":11}[fn.__module__]
    else:
        assert lookup("signal", engine="other") is None
        assert lookup("shared.signal")() == 11
        width = lookup("signal", engine="demo")()
    c = gf.Component()
    c.add_rectangle((1,0),0,0,width,1)
    return c
""")
    for order in ("alpha beta", "beta alpha"):
        run(
            tmp_path,
            f"""
import sys
import gdsfactory as gf
gf.open_store("store")
import alpha, beta, shared
kind = {kind!r}
for name in {order!r}.split() * 2:
    expected = {{"alpha":3,"beta":7}}[name]
    assert sys.modules[name].top(kind).xsize == expected
    with gf.build(library=name):
        assert shared.parent(kind).xsize == expected
        with gf.build(library="shared"):
            assert shared.parent(kind).xsize == expected
        assert shared.parent(kind).xsize == expected
        hits = len(shared.calls)
        assert shared.parent(kind).xsize == expected
        assert len(shared.calls) == hits
with gf.build(library="shared"):
    assert shared.parent(kind).xsize == 11
""",
        )


def test_loopback_does_not_register_implementation_functions(tmp_path: Path) -> None:
    run(
        tmp_path,
        """
import gdsfactory as gf

gf.open_store("store")
bend, straight = gf.c.bend_euler, gf.c.straight
assert len(gf.c.edge_coupler_array_with_loopback().get_netlist()["nets"]) == 8
gf.c.loop_mirror()
names = gf._gdsf.factory_names("cell")
for factory in (bend, straight):
    matches = [name for name in names if name.endswith("." + factory.__name__)]
    assert matches == [factory.cell_name], matches
# The warm-up builds SDK cells directly, then a design composes them.
with gf.build(tech=gf.gpdk.TECH.copy()):
    assert gf.get_cell("bend_euler") is bend
    assert gf.get_cell("straight") is straight
    gf.c.bend_euler180()
""",
    )


def test_router_reuses_public_factory_for_an_sdk_implementation(tmp_path: Path) -> None:
    run(
        tmp_path,
        """
import gdsfactory as gf
import gdsfactory.component_functions as cf
from gdsfactory.routing.route_single import _factory

gf.open_store("store")
for name in ("straight", "bend_euler"):
    implementation = getattr(cf, name)
    public = getattr(gf.c, name)
    assert _factory(implementation, name) is public
    assert gf.get_cell(name) is public
""",
    )


def test_registered_taper_is_resolved_before_passing_sdk_arguments(
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="guide"\n')
    (tmp_path / "guide.py").write_text("""
import gdsfactory as gf
from gdsfactory.routing.auto_taper import auto_taper_to_cross_section

@gf.cell
def taper(width1=0.5, width2=1.0):
    return gf.c.taper(length=7, width1=width1, width2=width2)

@gf.cell
def device():
    c = gf.Component()
    p = gf.Port(name="p", layer=(1,0), width=0.5, port_type="optical")
    xs = gf.CrossSection("stack", [((70,2),-2,2), ((1,0),-.5,.5)], [1], domain="optical")
    for factory, x in (("taper",7), (gf.c.taper,10), (gf.c.taper.cell_name,10)):
        far = auto_taper_to_cross_section(c,p,xs,{p.cross_section_name:factory})
        assert far.x == x
        assert (far.cross_section == xs) == (x == 10)
    assert gf.c.taper_electrical(width2=1).xsize == 10
    return c
""")
    run(tmp_path, "import guide; guide.device()")


def test_internal_primitives_are_pinned(tmp_path: Path) -> None:
    (tmp_path / "drawing.py").write_text("""
import gdsfactory as gf

@gf.cell
def compass():
    raise AssertionError("not the SDK compass")

@gf.cell
def rectangle():
    raise AssertionError("not the SDK rectangle")

@gf.cell
def pad():
    raise AssertionError("not the SDK pad")

@gf.cell
def drawing():
    assert gf.get_cell("compass") is compass
    assert gf.get_cell("rectangle") is rectangle
    assert gf.get_cell("pad") is pad
    assert len(gf.c.pad().ports) == 5
    assert gf.c.marker_te().xsize > 0
    return gf.c.pad_array()
""")
    run(
        tmp_path,
        """
import gdsfactory as gf
gf.open_store("store")
import drawing
assert drawing.drawing().xsize > 0
""",
    )


def test_two_technologies_in_one_package(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="processes"\n')
    package = tmp_path / "processes"
    package.mkdir()
    (package / "__init__.py").touch()
    for name, layer in [("red", 3), ("blue", 7)]:
        directory = package / name
        directory.mkdir()
        (directory / "__init__.py").touch()
        (directory / "tech.py").write_text(f"""
from gdsfactory.technology.layer_map import LayerMap

class LAYER(LayerMap):
    WG = ({layer}, 0)
from gdsfactory import Technology
TECH = Technology(layers=LAYER)
""")
        (directory / "cells.py").write_text(f"""
import gdsfactory as gf

@gf.xsection
def rail():
    return gf.rect(({layer}, 0), {layer})

@gf.cell
def tile():
    profile = gf.get_cross_section("rail")
    assert profile.layer == gf.get_layer("WG")
    c = gf.Component()
    c.add_rectangle(profile.layer, 0,0,profile.width,1)
    return c

@gf.cell
def parent():
    from processes.red.cells import helper
    return helper()

@gf.cell
def helper():
    return gf.get_component("tile")
""")
    run(
        tmp_path,
        """
import gdsfactory as gf
from processes.red import cells as red
from processes.blue import cells as blue
assert red.parent().xsize == 3
assert blue.parent().xsize == 7
with gf.build(library="processes.blue"):
    assert red.parent().xsize == 7
assert red.parent().xsize == 3
""",
    )
