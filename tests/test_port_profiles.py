"""A physical interface remains usable without the factory that drew it."""

import subprocess
import sys
from pathlib import Path

import gdsfactory as gf
import pytest


@pytest.mark.parametrize("source", ["store", "gds", "oas"])
def test_port_profile_without_factory(tmp_path: Path, source: str) -> None:
    (tmp_path / "profiles.py").write_text(
        """
import gdsfactory as gf

@gf.xsection
def stack():
    return gf.CrossSection(
        "stack", [((2, 1), 1, 2), ((7, 0), -0.3, 0.3)],
        core_bands=[1], domain="optical", radius_min=8,
    )
"""
    )
    build = """
import gdsfactory as gf
from pathlib import Path
gf.open_store("store")
from profiles import stack

@gf.cell
def block():
    c = gf.Component()
    c.add_port("probe", 1, 2, 90, stack())
    return c

for name, cell in [("block", block()), ("trace", gf.c.straight(cross_section=stack()))]:
    Path(name).write_text(cell.cell_name())
    cell.write_gds(name + ".gds")
    cell.write_oas(name + ".oas")
"""
    read = """
import sys
from pathlib import Path
import gdsfactory as gf
source = sys.argv[1]
gf.open_store("store" if source == "store" else "fresh")
for name in ("block", "trace"):
    if source == "store":
        cell = gf._gdsf.current_session().load_component(Path(name).read_text())
    elif source == "gds":
        cell = gf.import_gds(name + ".gds")
    else:
        cell = gf.import_oas(name + ".oas")
    for port in cell.ports:
        assert port.width == 0.6, port.width
        assert tuple(port.layer) == (7, 0)
        xs = port.cross_section
        assert xs.core_bands == [1]
        assert xs.radius_min == 8
        assert xs.domain == port.domain == "optical"
        assert xs.bands() == [((2, 1), 1, 2), ((7, 0), -0.3, 0.3)]
        assert port.width == xs.width
        assert port.cross_section_name == "profiles.stack"
    assert len(cell.ports.filter(width=0.6)) == len(cell.ports) > 0
    grown = gf.c.extend_ports(component=cell, length=3)
    for port in grown.ports:
        assert port.cross_section.bands() == xs.bands()
assert "profiles" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", build], cwd=tmp_path, check=True)
    (tmp_path / "profiles.py").write_text('raise AssertionError("must not import")\n')
    subprocess.run([sys.executable, "-c", read, source], cwd=tmp_path, check=True)


def test_equal_factory_names_do_not_alias_distinct_port_values() -> None:
    # Two files can name the same factory at different revisions.
    children = []
    for width in (0.7, 1.2):
        xs = gf.CrossSection(
            "track", [((5, 0), -width / 2, width / 2)], domain="optical"
        )
        xs = xs._published(
            "track",
            {
                "kind": "cross_section",
                "definition": "tracks.line",
                "params": {},
            },
            0,
        )
        p = gf.Port(name="p", cross_section=xs)
        child = gf.c.straight(cross_section=p.cross_section)
        assert child.ports[0].width == pytest.approx(width)
        assert child.ports[0].cross_section_name == "tracks.line"
        children.append(child)
    assert children[0].key != children[1].key


def test_asymmetric_extension_keys_include_port_mirror() -> None:
    xs = gf.CrossSection(
        "off", [((1, 0), -0.25, 0.25), ((2, 0), 1.5, 2.5)], domain="optical"
    )
    for mirror in (False, True):
        c = gf.Component()
        c.add_port("arm", 0, 0, 0, xs, mirror=mirror)
        grown = gf.c.extend_ports(component=c, length=4)
        (aux,) = grown.get_polygons_points(by="tuple")[(2, 0)]
        assert all((y > 0) == mirror for _, y in aux)


def test_odd_dbu_port_width() -> None:
    xs = gf.CrossSection("odd", [((1, 0), -0.25, 0.251)])
    p = gf.Port(name="input", cross_section=xs)
    assert p.width == p.cross_section.width == 0.501
