"""Component and build grids are selected by the technology.

Runs under `just python-test`.
"""

import pathlib
import subprocess
import sys

import gdsfactory as gf
import pytest
from gdsfactory import _gdsf
from gdsfactory._removed import MigrationError


def test_kcl_dbu_is_the_default_and_read_only() -> None:
    assert gf.kcl.dbu == 0.001
    component = gf.Component()
    assert component.kcl.dbu == 0.001
    with gf.build(tech=gf.gpdk.TECH.copy(dbu=0.0005)):
        assert gf.kcl.dbu == 0.0005
        assert component.kcl.dbu == 0.001
    assert gf.kcl.to_dbu(1.0) == 1000.0
    assert gf.kcl.to_um(1000.0) == 1.0

    with pytest.raises(MigrationError, match="Technology"):
        gf.kcl.__setattr__("dbu", 0.0005)


def test_technology_dbu_is_read_only() -> None:
    tech = gf.gpdk.TECH
    assert tech.dbu == 0.001
    with pytest.raises(AttributeError):
        tech.__setattr__("dbu", 0.0005)


def test_legacy_grid_setting_has_no_effect(tmp_path: pathlib.Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\n\n[tool.gdsfactory.units]\ndbu = 0.0005\n'
    )
    assert not hasattr(_gdsf, "project_dbu")
    result = subprocess.run(
        [sys.executable, "-c", "import gdsfactory as gf; print(gf.kcl.dbu)"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "0.001"


def _run(tmp_path: pathlib.Path, code: str) -> subprocess.CompletedProcess[str]:
    import textwrap

    code = (
        "import gdsfactory as gf\nfrom x import TECH\nwith gf.build(tech=TECH):\n"
        + textwrap.indent(code, "    ")
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


def _declare(tmp_path: pathlib.Path, dbu: float) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname="x"\n')
    (tmp_path / "x.py").write_text(
        f"from gdsfactory.gpdk import TECH as BASE\nTECH = BASE.copy(dbu={dbu!r})\n"
    )


def test_width_construction_uses_project_grid(tmp_path: pathlib.Path) -> None:
    _declare(tmp_path, 0.002)
    result = _run(
        tmp_path,
        """import gdsfactory as gf
xs = gf.cross_section.strip(width=0.502)
assert xs.width == 0.504
assert gf.rect((1, 0), 0.5012).width == 0.5
assert gf.Port(width=0.502, layer=(1, 0)).width == 0.504
s = gf.c.straight(cross_section=xs)
assert s["o1"].width == 0.504
assert {y for _, y in s.polygons((1, 0))[0]} == {-0.252, 0.252}
""",
    )
    assert result.returncode == 0, result.stderr


def test_taper_uses_project_grid(tmp_path: pathlib.Path) -> None:
    _declare(tmp_path, 0.002)
    result = _run(
        tmp_path,
        """import gdsfactory as gf
xs = gf.CrossSection("stack", [((70,2),-2,2), ((42,0),-.5,.5)], [1], domain="optical")
c = gf.c.taper(width1=0.502, width2=0.506, cross_section=xs)
assert c["o1"].width == 0.504
assert c["o2"].width == 0.508
for p in c.ports:
    for layer, lo, hi in p.cross_section.bands():
        assert {y for x,y in c.polygons(layer)[0] if x == p.x} == {-lo, -hi}
""",
    )
    assert result.returncode == 0, result.stderr


def test_kdb_geometry_uses_project_grid(tmp_path: pathlib.Path) -> None:
    _declare(tmp_path, 0.002)
    result = _run(
        tmp_path,
        """import gdsfactory as gf
c = gf.Component()
c.add_rectangle((1, 0), gf.kdb.Box(0, 0, 500, 500))
c.add_polygon((2, 0), gf.kdb.Polygon([(0, 0), (1000, 0), (0, 500)]))
assert c.area((1, 0)) == c.area((2, 0)) == 1.0
assert (1.0, 1.0) in c.polygons((1, 0))[0]
assert (2.0, 0.0) in c.polygons((2, 0))[0]
shell = gf.kdb.Polygon([(0,0), (1000,0), (1000,1000), (0,1000)])
hole = gf.kdb.Polygon([(250,250), (750,250), (750,750), (250,750)])
c.add_polygon(shell, (3,0), holes=[hole])
assert c.area((3,0)) == 3.0
frame, = c.polygon_contours((3,0))
assert (2.0, 2.0) in frame.exterior
assert (1.5, 1.5) in frame.holes[0]
for t in (gf.kdb.Trans(1, True, 500, -250), gf.kdb.DTrans(1, True, 1, -0.5)):
    path = gf.Path([(0, 0), (1, 0)]).transform(t)
    assert tuple(path.points[0]) == (1, -0.5)
    assert abs(path.points[1,0] - 1) < 1e-12 and path.points[1,1] == 0.5
assert gf.Path([gf.kdb.Point(0, 0), gf.kdb.Point(500, 0)]).length() == 1
""",
    )
    assert result.returncode == 0, result.stderr


def test_declaration_sets_the_grid_before_any_store(tmp_path: pathlib.Path) -> None:
    _declare(tmp_path, 0.0005)
    result = _run(tmp_path, "import gdsfactory as gf; print(gf.kcl.dbu)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.0005"


@pytest.mark.parametrize("suffix", ["gds", "oas"])
@pytest.mark.parametrize("dbu", [0.0005, 0.002])
def test_layout_readers_never_reinterpret_a_different_grid(
    tmp_path: pathlib.Path, suffix: str, dbu: float
) -> None:
    _declare(tmp_path, dbu)
    path = tmp_path / f"tile.{suffix}"
    own = _run(
        tmp_path,
        "import gdsfactory as gf; "
        "c = gf.Component('tile'); c.add_rectangle((1, 0), 0, 0, 6, 2); "
        f"c.write({path.name!r}); "
        f"assert gf.Component.read({path.name!r}).xsize == 6; "
        f"assert gf.read_gds({path.name!r})[0].ysize == 2",
    )
    assert own.returncode == 0, own.stderr
    for read in (
        lambda: gf.Component.read(path),
        lambda: gf.Component.read(path, cellname="tile"),
        lambda: gf.import_gds(str(path)),
    ):
        with pytest.raises(ValueError, match="database unit.*project"):
            read()
    assert gf.kcl.dbu == 0.001


def test_store_records_the_declaration(tmp_path: pathlib.Path) -> None:
    _declare(tmp_path, 0.0005)
    first = _run(tmp_path, "import gdsfactory as gf; gf._store(); print(gf.kcl.dbu)")
    assert first.returncode == 0, first.stderr
    assert first.stdout.strip() == "0.0005"

    # The store recorded the grid: a second open reads it back.
    second = _run(tmp_path, "import gdsfactory as gf; gf._store(); print(gf.kcl.dbu)")
    assert second.returncode == 0, second.stderr
    assert second.stdout.strip() == "0.0005"


def test_changed_grid_regenerates_the_library_store(
    tmp_path: pathlib.Path,
) -> None:
    _declare(tmp_path, 0.0005)
    assert _run(tmp_path, "import gdsfactory as gf; gf._store()").returncode == 0

    _declare(tmp_path, 0.001)
    result = _run(tmp_path, "import gdsfactory as gf; print(gf._store().dbu)")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.001"
