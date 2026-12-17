"""The component API keeps native hole ownership; lists are just a projection."""

import subprocess
import sys
from pathlib import Path

import gdsfactory as gf
import numpy as np
import pytest

L = (1, 0)


def square(r: float) -> list[tuple[float, float]]:
    return [(-r, -r), (r, -r), (r, r), (-r, r)]


def solid(r: float) -> gf.Component:
    c = gf.Component()
    c.add_polygon(square(r), L)
    return c


def frame() -> gf.Component:
    c = gf.Component()
    c.add_polygon(np.array(square(5)), L, holes=[square(3)])
    return c


def check_frame(c: gf.Component) -> None:
    (polygon,) = c.polygon_contours(L)
    assert len(polygon.exterior) == 5
    (hole,) = polygon.holes
    assert len(hole) == 5
    assert polygon.exterior[0] == polygon.exterior[-1]
    assert hole[0] == hole[-1]
    assert c.area(L) == 64


def test_subtract_union_offset_keep_hole_ownership() -> None:
    c = gf.boolean(solid(5), solid(3), "not", layer=L)
    check_frame(c)
    island = gf.boolean(c, solid(1), "or", layer=L)
    assert island.area(L) == 68
    assert sorted(len(p.holes) for p in island.polygon_contours(L)) == [0, 1]
    island.offset(layer=L, distance=0.5)
    assert island.area(L) == 105
    assert sorted(len(p.holes) for p in island.polygon_contours(L)) == [0, 1]
    island.offset(layer=L, distance=0.5)
    assert island.area(L) == 144
    assert not island.polygon_contours(L)[0].holes


def test_holes_are_local_not_global_subtraction() -> None:
    c = frame()
    c.add_rectangle(L, 1, -1, 4, 1)
    assert c.area(L) == 68
    c = gf.merge(c)
    assert c.area(L) == 68
    assert len(c.polygon_contours(L)[0].holes) == 1


def test_no_bridge_through_layer_copy_trim_raster_and_mesh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gdsfactory.export.to_np import to_np
    from gdsfactory.export.to_stl import _triangles
    from gdsfactory.functions import extract, trim

    c = frame()

    def no_walk(*args: object, **kwargs: object) -> None:
        pytest.fail("native material consumer requested a legacy point list")

    for name in ("polygons", "get_polygons", "get_polygons_points"):
        monkeypatch.setattr(gf.Component, name, no_walk)
    check_frame(extract(c, layers=[L]))
    check_frame(trim(c, domain=square(6)))
    image = to_np(c, layers=[L], nm_per_pixel=1000, pad_width=0)
    assert image.sum() == 64
    assert image[5, 5] == 0
    cap_area = wall_area = 0.0
    for a, b, d in _triangles(c, L, 0, 1):
        normal = np.cross(b - a, d - a)
        if normal[2] > 0:
            cap_area += normal[2] / 2
        elif normal[2] == 0:
            wall_area += float(np.linalg.norm(normal)) / 2
    assert cap_area == 64
    assert wall_area == 64


def test_hole_units_and_validation_are_atomic() -> None:
    c = gf.Component()
    raw = gf.kdb.Polygon
    c.add_polygon(L, raw(square(5000)), holes=[raw(square(3000))])
    check_frame(c)
    for holes in ([square(5)], [square(6)], [square(2), square(1)], [square(0)]):
        with pytest.raises(ValueError, match="contour"):
            c.add_polygon(square(5), L, holes=holes)
    with pytest.raises(ValueError, match="DBU"):
        c.add_polygon(raw(square(5000)), L, holes=[square(3)])
    check_frame(c)


@pytest.mark.parametrize("suffix", ["gds", "oas"])
@pytest.mark.parametrize("metadata", [True, False])
def test_file_projection_is_local_and_import_resolves_walks(
    tmp_path: Path, suffix: str, metadata: bool
) -> None:
    c = frame()
    before = c.polygon_contours(L)
    (walk,) = c.polygons(L)
    assert len(walk) > 10
    assert walk[0] == walk[-1]
    path = c.write(tmp_path / f"frame.{suffix}", with_metadata=metadata)
    check_frame(gf.Component.read(path))
    assert c.polygon_contours(L) == before


@gf.cell
def perforated() -> gf.Component:
    c = gf.Component()
    # An exact port makes this an off-grid cell: ordinary cells settle on
    # their own grid, not in a future placement frame.
    c.add_port("o1", center=(5.0004, 0), orientation=0, width=1, layer=L)
    c.add_polygon(square(5), L, holes=[square(3.0004)])
    return c


@pytest.mark.parametrize(
    ("left", "right", "count", "area"),
    [(0.0004, 6.0, 1, 64.0), (1.9999, 2.0001, 1, 100.0), (0.0004, 9.9996, 2, 40.0)],
)
def test_grid_contact_collapse_and_split(
    left: float, right: float, count: int, area: float
) -> None:
    c = gf.Component()
    c.add_polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        L,
        holes=[[(left, 2), (right, 2), (right, 8), (left, 8)]],
    )
    parts = c.polygon_contours(L)
    assert len(parts) == count
    assert all(not p.holes for p in parts)
    assert len(c.polygons(L)) == count
    assert c.area(L) == pytest.approx(area)
    (original,) = c.polygon_contours(L, exact=True)
    assert min(x for x, _ in original.holes[0]) == pytest.approx(left)


@pytest.mark.parametrize("suffix", ["gds", "oas"])
def test_wide_import_does_not_requantize_a_bridged_hole(
    tmp_path: Path, suffix: str
) -> None:
    c = gf.Component()
    hull = [(0, 0), (2_000_000_000, 0), (2_000_000_000, 10_000), (0, 10_000)]
    cut = [(1111, 123), (1_999_999_901, 4444), (6666, 8888)]
    c.add_polygon(gf.kdb.Polygon(hull), L, holes=[gf.kdb.Polygon(cut)])
    path = tmp_path / f"wide.{suffix}"
    c.write(path, with_metadata=False)
    (p,) = gf.Component.read(path).polygon_contours(L)

    def dbu(ring: tuple[tuple[float, float], ...]) -> set[tuple[int, int]]:
        return {(round(x * 1000), round(y * 1000)) for x, y in ring}

    assert dbu(p.exterior) == set(hull)
    assert len(p.holes) == 1
    assert dbu(p.holes[0]) == set(cut)


def test_native_plot_reindexes_stored_children(tmp_path: Path) -> None:
    # The store's IDs for a cached hierarchy are not indices in this plot's
    # much smaller library. A missing target would also draw a child at (0, 0).
    parent = gf.Component()
    parent << gf.c.rectangle(size=(30, 10))
    (parent << gf.c.ring_single(radius=12)).dmove((45, 20))
    path = tmp_path / "placed.gds"
    parent.write(path)
    assert gf.plot(parent, show=False) == gf.plot(path, show=False)


@pytest.mark.parametrize("pattern", ["solid", "dotted", "hollow"])
def test_native_and_file_plots_have_no_bridge(
    pattern: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from io import BytesIO

    from gdsfactory import _show
    from gdsfactory.technology import LayerViews
    from PIL import Image

    views = LayerViews.from_json(
        json.dumps(
            {
                "layer_views": {
                    "frame": {
                        "layer": [1, 0],
                        "hatch_pattern": pattern,
                        "transparent": pattern == "hollow",
                    }
                }
            }
        )
    )
    c = frame()
    path = tmp_path / "frame.gds"
    c.write(path, with_metadata=False)

    def no_file(*args: object, **kwargs: object) -> None:
        pytest.fail("PNG rendering of a component must not write a GDS")

    monkeypatch.setattr(_show, "write_gds", no_file)
    for source in (c, path):
        png = gf.plot(
            source, show=False, width=120, height=120, pixel_size=10, layer_views=views
        )
        pixels = np.asarray(Image.open(BytesIO(png)))
        background = pixels[0, 0]
        assert np.all(pixels[32:88, 32:88] == background)
        assert np.any(pixels[29:31, 40:80] != background)
        # A bridge to the left at y = ±3 would cross this material.
        if pattern == "hollow":
            assert np.all(pixels[12:108, 13:27] == background)
        else:
            assert np.any(pixels[12:108, 13:27] != background)


def test_magnification_recovers_a_sub_grid_opening_after_a_preview() -> None:
    c = gf.Component()
    c.add_polygon(
        [(0, 0), (10, 0), (10, 10), (0, 10)],
        L,
        holes=[[(1.9999, 2), (2.0001, 2), (2.0001, 8), (1.9999, 8)]],
    )
    assert not c.polygon_contours(L)[0].holes
    assert len(c.polygon_contours(L, exact=True)[0].holes) == 1
    mid = gf.Component()
    mid.add_ref_off_grid(c, 0.0004, 0, angle=90, reflection=True)
    top = gf.Component()
    top.add_ref_off_grid(mid, angle=-90, mag=10)
    top.flatten()
    (p,) = top.polygon_contours(L)
    (hole,) = p.holes
    # The composed transform is (10x, -10y - 0.004).
    assert set(hole) == {(x, y) for x in (19.999, 20.001) for y in (-80.004, -20.004)}


def test_reopen_reads_native_contours_without_rerunning_factory(tmp_path: Path) -> None:
    source = tmp_path / "plate.py"
    source.write_text(
        """
from pathlib import Path
import gdsfactory as gf
gf.open_store("plate.gdsf")

@gf.cell
def plate():
    with Path("calls").open("a") as f:
        f.write("called\\n")
    c = gf.Component()
    c.add_polygon([(0,0),(10,0),(10,10),(0,10)],(1,0),
                  holes=[[(2,2),(8,2),(8,8),(2,8)]])
    return c

c = plate()
p, = c.polygon_contours((1,0))
assert len(p.holes)==1 and len(p.holes[0])==5
assert c.area((1,0))==64
""",
        encoding="utf-8",
    )
    for _ in range(2):
        subprocess.run([sys.executable, str(source)], cwd=tmp_path, check=True)
    assert (tmp_path / "calls").read_text().splitlines() == ["called"]


def test_exact_interior_remains_attached_through_cached_placement() -> None:
    perforated()
    c = perforated()
    check_frame(c)
    (polygon,) = c.polygon_contours(L, exact=True)
    assert max(x for x, _ in polygon.holes[0]) == pytest.approx(3.0004)
    parent = gf.Component()
    ref = parent.add_ref(c)
    ref.mirror_x()
    ref.rotate(90)
    ref.dmove((20, 0))
    parent.flatten()
    check_frame(parent)
    assert min(x for x, _ in parent.polygon_contours(L)[0].holes[0]) == 17
