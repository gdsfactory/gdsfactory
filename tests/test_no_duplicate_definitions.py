"""One definition per gdsfactory name: each name 9.51 binds to one object is one
object here too, and no `@mirrors` target is declared twice."""

from __future__ import annotations

import ast
import collections
import pathlib
import subprocess
import sys
import textwrap

import gdsfactory as gf

PACKAGE = pathlib.Path(gf.__file__).parent

# The presets `component_functions.xsections` re-exports from `gf.cross_section`.
PRESETS = (
    "gs",
    "gsg",
    "heater_metal",
    "metal_routing",
    "npp",
    "pin",
    "pn",
    "pn_ge_detector_si_contacts",
    "rib",
    "rib2",
    "rib_heater_doped",
    "strip",
    "strip_heater_doped",
    "strip_heater_metal",
    "strip_heater_metal_undercut",
    "strip_rib_tip",
)


def test_mirrors_targets_are_unique() -> None:
    """Every `@mirrors("<gdsfactory path>")` names its target once in the
    package: a second declaration is a second definition of the same name."""
    seen: dict[str, list[str]] = collections.defaultdict(list)
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                continue
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                func = decorator.func
                name = (
                    func.id
                    if isinstance(func, ast.Name)
                    else getattr(func, "attr", None)
                )
                if name != "mirrors" or not decorator.args:
                    continue
                target = decorator.args[0]
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    seen[target.value].append(
                        f"{path.relative_to(PACKAGE)}:{node.lineno}"
                    )
    assert seen, "found no @mirrors declarations"
    repeated = {target: where for target, where in seen.items() if len(where) > 1}
    assert not repeated, f"@mirrors targets declared more than once: {repeated}"


def test_preset_profile_is_named_after_its_function() -> None:
    profile = gf.cross_section.strip()
    assert profile.name == "strip"
    assert gf.cross_section.strip(name="custom").name == "custom"
    # The qualified name stays the store key the profile is referenced by.
    assert profile.reference is not None
    assert profile.reference["definition"] == "gdsfactory.cross_section.presets.strip"


def test_component_functions_presets_are_the_cross_section_presets() -> None:
    from gdsfactory.component_functions import xsections

    for name in PRESETS:
        assert getattr(xsections, name) is getattr(gf.cross_section, name), name


def _run(code: str) -> None:
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        check=True,
        capture_output=True,
        text=True,
    )


def test_get_cross_section_takes_cladding_whatever_imports_first() -> None:
    """`strip` resolves to the 9.51 signature (with `cladding_layers`) whether
    the library or the preset module is imported first."""
    check = """
        plain = gf.get_cross_section("strip")
        xs = gf.get_cross_section("strip", cladding_layers=["SLAB90"], cladding_offsets=[3])
        assert len(xs.bands()) == len(plain.bands()) + 1, xs.bands()
    """
    _run(
        "import gdsfactory as gf\nimport gdsfactory.components\n"
        + textwrap.dedent(check)
    )
    _run(
        "import gdsfactory as gf\nimport gdsfactory.component_functions.xsections\n"
        "import gdsfactory.components\n" + textwrap.dedent(check)
    )
    _run(
        "import gdsfactory as gf\n"
        + textwrap.dedent(check)
        + "import gdsfactory.components\n"
        + textwrap.dedent(check)
    )


def test_one_get_component() -> None:
    from gdsfactory.pdk import get_active_pdk

    assert gf.pdk.get_component is gf.get_component
    component = gf.components.straight(length=3)
    assert gf.get_component(component) is component
    assert gf.pdk.get_component(component) is component
    assert get_active_pdk().get_component(component) is component
    assert (
        get_active_pdk().get_component("straight", length=3).name
        == gf.get_component("straight", length=3).name
    )


def test_pin_is_dpin() -> None:
    import gdsfactory.typings

    assert gf.Pin is gf.DPin
    assert gf.kf.DPin is gf.DPin
    assert gdsfactory.typings.Pin is gf.DPin
