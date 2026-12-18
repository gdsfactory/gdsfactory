"""Bare profile names must not escape their PDK's namespace."""

import subprocess
import sys
from pathlib import Path

import gdsfactory as gf
import pytest


def test_explicit_factory_takes_precedence_over_a_library_preset() -> None:
    def guide(width: float = 0.7) -> gf.CrossSection:
        return gf.rect((64, 1), width)

    with pytest.raises(TypeError):
        gf.gpdk.TECH.copy(cross_sections={"strip": guide})
    assert gf.get_cross_section(guide).width == pytest.approx(0.7)
    spec = {"cross_section": guide, "settings": {"width": 2}}
    assert gf.get_cross_section(spec).layer == (64, 1)
    assert gf.get_cross_section(spec).width == 2
    assert gf.get_cross_section("rib").layer == (1, 0)


def test_generic_view_keeps_project_profiles_without_a_layer_map(
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="example"\n')
    (tmp_path / "example.py").write_text(
        "import gdsfactory as gf\n"
        "@gf.xsection\n"
        "def strip():\n"
        "    return gf.rect((71, 2), 0.56)\n"
    )
    script = """
import gdsfactory as gf
gf.open_store("cache")
import example
assert gf.get_cross_section("strip").layer == (71, 2)
assert gf.pdk.cross_section_factory("strip",prefix="other")().layer == (1, 0)
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)


@pytest.mark.parametrize("restart", [False, True])
def test_scoped_profile_choices_in_cached_parents(
    tmp_path: Path, restart: bool
) -> None:
    """Fallback, a unique declaration and caught ambiguity are all inputs."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname="demo"\n')
    for package in ("fabric", "fabrication"):
        folder = tmp_path / package
        folder.mkdir()
        (folder / "__init__.py").touch()
        for module in ("one", "two", "three"):
            (folder / f"{module}.py").write_text(
                "import gdsfactory as gf\n"
                "@gf.xsection\n"
                "def strip():\n"
                "    return gf.rect((17, 0), 0.7)\n"
            )
    (tmp_path / "design.py").write_text("""
import gdsfactory as gf
from gdsfactory.pdk import cross_section_factory
runs = []

@gf.cell
def child():
    runs.append("child")
    try:
        fn = cross_section_factory("strip", prefix="fabric")
    except ValueError as error:
        width = 4 if "fabric.three.strip" in str(error) else 3
    else:
        # Selection alone matters, even without calling the factory.
        width = 2 if fn.__module__ == "fabric.one" else 1
    c = gf.Component()
    c.add_rectangle((1, 0), 0, 0, width, 1)
    return c

@gf.cell
def parent():
    runs.append("parent")
    c = gf.Component()
    c.add_rectangle((2, 0), 0, 0, child().xsize, 1)
    return c
""")
    setup = """
import gdsfactory as gf
gf.open_store("cache")
from design import parent, runs

def check(width, rebuilt=True):
    runs.clear()
    assert parent().xsize == width, (width, runs)
    assert runs == (["parent", "child"] if rebuilt else []), runs
    runs.clear()
    assert parent().xsize == width and not runs
"""
    stages = [
        "check(1)\nimport fabrication.one\ncheck(1, False)",
        "import fabric.one\ncheck(2)",
        "import fabric.one, fabric.two\ncheck(3)",
        "import fabric.one, fabric.two, fabric.three\ncheck(4)",
    ]
    for stage in stages if restart else ["\n".join(stages)]:
        subprocess.run([sys.executable, "-c", setup + stage], cwd=tmp_path, check=True)


@pytest.mark.parametrize("order", ["alpha,zed", "zed,alpha"])
def test_bare_profiles_use_live_and_reopened_prefixes(
    tmp_path: Path, order: str
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="app"\n')
    for name, layer in [("alpha", 41), ("zed", 63)]:
        package = tmp_path / name
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "profiles.py").write_text(
            "import gdsfactory as gf\n"
            "@gf.xsection\n"
            "def rail(width=0.5):\n"
            f"    return gf.rect(({layer}, 0), width)\n"
        )
    script = """
import importlib,sys
import gdsfactory as gf
from gdsfactory.pdk import cross_section_factory
if sys.argv[1]:
    for name in sys.argv[1].split(','):
        importlib.import_module(name+'.profiles')
    assert cross_section_factory('rail',prefix='zed').__module__ == 'zed.profiles'
gf.open_store('cache')
for prefix, layer in [('zed',63), ('alpha',41), ('zed',63)]:
    assert cross_section_factory('rail',prefix=prefix)().layer == (layer,0)
assert cross_section_factory('rail',prefix='ze') is None
assert cross_section_factory('strip',prefix='ze')().layer == (1,0)
assert cross_section_factory('zed.profiles.rail',prefix='alpha')().layer == (63,0)
"""
    for imports in (order, ""):
        subprocess.run(
            [sys.executable, "-c", script, imports], cwd=tmp_path, check=True
        )


def test_an_ambiguous_prefix_does_not_choose_a_layer_alphabetically(
    tmp_path: Path,
) -> None:
    package = tmp_path / "processes"
    package.mkdir()
    (package / "__init__.py").touch()
    for name, layer in [("one", 17), ("two", 23)]:
        (package / f"{name}.py").write_text(
            "import gdsfactory as gf\n"
            "@gf.xsection\n"
            "def core():\n"
            f"    return gf.rect(({layer}, 0), 0.5)\n"
        )
    script = """
import gdsfactory as gf
from processes import two, one
from gdsfactory.pdk import cross_section_factory
try:
    cross_section_factory('core',prefix='processes')
except ValueError as error:
    assert "processes.one.core" in str(error) and "processes.two.core" in str(error)
else:
    raise AssertionError("ambiguous profile picked a layer")
assert cross_section_factory('processes.two.core',prefix='processes')().layer == (23, 0)
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)
