"""Electrical profiles resolve in the caller's process only when used."""

import subprocess
import sys
from pathlib import Path

import gdsfactory as gf
import pytest
from gdsfactory._migration import GdsfDeprecationWarning
from gdsfactory.component_functions._profile import resolve_profile


def test_rect_overrides_only_resolve_missing_fields() -> None:
    def unavailable() -> gf.CrossSection:
        raise AssertionError("no default needed for a complete rectangle")

    xs = gf.CrossSection(
        "stack", [((1, 0), -2, 2), ((2, 0), -1, 1)], core_bands=[1], domain="electrical"
    )
    with pytest.warns(GdsfDeprecationWarning):
        assert resolve_profile(layer=(4, 0), width=6, default=unavailable).width == 6
    with pytest.warns(GdsfDeprecationWarning):
        assert resolve_profile(layer=(4, 0), default=xs).width == 2
    with pytest.warns(GdsfDeprecationWarning):
        assert resolve_profile(width=7, default=xs).layer == (2, 0)
    corner = gf.c.wire_corner(cross_section=xs)
    assert set(corner.layers) == {(2, 0)}
    assert corner.xsize == corner.ports[0].width == 2


@pytest.mark.parametrize("case", ["explicit", "default", "heater"])
def test_electrical_defaults(tmp_path: Path, case: str) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "tracks"\nversion = "0.1.0"\n'
    )
    package = tmp_path / "tracks"
    package.mkdir()
    layers = ", M3=(90, 0)" if case == "default" else ""
    (package / "layers.py").write_text(
        "from gdsfactory.technology.layer_map import LayerMap\n"
        f'LAYER = LayerMap("tracks", TRACE=(14, 0), FILM=(15, 0), CORE=(16, 0){layers})\n'
    )
    (package / "__init__.py").write_text(
        """
from .layers import LAYER
import gdsfactory as gf

@gf.xsection
def metal_routing():
    return gf.CrossSection("trace", [((14, 0), -2, 2)], domain="electrical")

@gf.xsection
def heater_metal():
    return gf.CrossSection("film", [((15, 0), -1, 1)], domain="electrical")

@gf.xsection
def strip():
    return gf.CrossSection("core", [((16, 0), -0.2, 0.2)], domain="optical")

@gf.xsection
def strip_heater_metal():
    return gf.CrossSection(
        "heated", [((16, 0), -0.2, 0.2), ((15, 0), -1, 1)], domain="optical"
    )

@gf.cell
def contact():
    c = gf.Component()
    c.add_rectangle((14, 0), -2, -2, 2, 2)
    c.add_port("e1", -2, 0, 180, metal_routing())
    c.add_port("e3", 2, 0, 0, metal_routing())
    return c

@gf.cell
def turn(kind: int, explicit: bool):
    factory = (gf.c.wire_corner, gf.c.wire_corner45, gf.c.wire_corner45_straight)[kind]
    return factory(cross_section=metal_routing()) if explicit else factory()

@gf.cell
def device():
    return gf.c.straight_heater_metal(via_stack=contact)
"""
    )
    read = """
import sys
import gdsfactory as gf
gf.open_store("store")
import tracks
case = sys.argv[1]
if case == "heater":
    assert set(tracks.device().layers) == {(14, 0), (15, 0), (16, 0)}
else:
    for kind in range(3):
        c = tracks.turn(kind, case == "explicit")
        assert set(c.layers) == {(14, 0)}, (kind, c.layers)
"""
    for _ in range(2):
        subprocess.run([sys.executable, "-c", read, case], cwd=tmp_path, check=True)
