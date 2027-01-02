"""The misc batch of gdsfactory 9.51 arguments: diff/difftest, pack, grid,
simulation_settings, add_pins, functions and path.

Expected values were taken from gdsfactory 9.51 with the same calls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass
import pathlib
import warnings
from functools import partial

import gdsfactory as gf
import pytest
from gdsfactory._migration import GdsfDivergenceWarning
from gdsfactory.add_pins import add_electrical_pins, add_settings_label
from gdsfactory.difftest import GeometryDifference, diff, difftest
from gdsfactory.functions import get_polygons, remove_shapes_near_exclusion
from gdsfactory.gpdk.simulation_settings import si, sin, sio2

_Box = tuple[float, float, float, float]


def _boxes(c: gf.Component) -> list[_Box]:
    return [
        (round(r.xmin, 3), round(r.ymin, 3), round(r.xmax, 3), round(r.ymax, 3))
        for r in c.insts
    ]


def _rect(w: float, h: float) -> gf.Component:
    return gf.components.rectangle(size=(w, h))


# --- diff / difftest -------------------------------------------------------


@pytest.fixture
def sliver_pair(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    a, b = tmp_path / "a.gds", tmp_path / "b.gds"
    gf.components.straight(length=10).write_gds(str(a))
    gf.components.straight(length=10.002).write_gds(str(b))
    return a, b


def test_diff_counts_slivers_unless_ignored(
    sliver_pair: tuple[pathlib.Path, pathlib.Path],
) -> None:
    a, b = sliver_pair
    result = diff(a, b, test_name="d1")
    assert result
    assert [(lay.layer, round(lay.xor_area, 6)) for lay in result.layers] == [
        ((1, 0), 0.001)
    ]
    assert not diff(a, b, test_name="d2", ignore_sliver_differences=True)
    # A zero tolerance makes a 2 dbu sliver a real difference.
    assert diff(
        a, b, test_name="d3", ignore_sliver_differences=True, sliver_tolerance=0
    )
    with pytest.raises(ValueError, match="must be positive"):
        diff(a, b, test_name="d4", sliver_tolerance=-1)


def test_diff_cell_names_and_labels(tmp_path: pathlib.Path) -> None:
    c1 = gf.Component(name="L1")
    c1.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(1, 0))
    c1.add_label(text="a", position=(0, 0), layer=(10, 0))
    c2 = gf.Component(name="L2")
    c2.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(1, 0))
    c2.add_label(text="b", position=(0, 0), layer=(10, 0))
    p1, p2 = tmp_path / "l1.gds", tmp_path / "l2.gds"
    c1.write_gds(str(p1))
    c2.write_gds(str(p2))
    assert diff(p1, p2, test_name="n1")
    assert not diff(p1, p2, test_name="n2", ignore_label_differences=True)
    # Cell names count only when asked; the geometry is the same.
    assert not diff(
        p1,
        p2,
        test_name="n3",
        ignore_label_differences=True,
        ignore_cell_name_differences=True,
    )
    assert diff(
        p1,
        p2,
        test_name="n4",
        ignore_label_differences=True,
        ignore_cell_name_differences=False,
    )


def test_difftest_missing_reference_is_written_and_fails(
    tmp_path: pathlib.Path,
) -> None:
    c = gf.components.straight(length=7)
    ref, run = tmp_path / "ref", tmp_path / "run"
    with pytest.raises(AssertionError, match="not found"):
        difftest(c, test_name="s7", dirpath=ref, dirpath_run=run)
    assert (ref / "s7.gds").exists()
    # Byte-identical now: passes.
    difftest(c, test_name="s7", dirpath=ref, dirpath_run=run)


def test_difftest_sliver_options(tmp_path: pathlib.Path) -> None:
    ref, run = tmp_path / "ref", tmp_path / "run"
    ref.mkdir()
    gf.components.straight(length=10).write_gds(str(ref / "s.gds"))
    c = gf.components.straight(length=10.002)
    with pytest.raises(GeometryDifference):
        difftest(c, test_name="s", dirpath=ref, dirpath_run=run)
    difftest(
        c,
        test_name="s",
        dirpath=ref,
        dirpath_run=run,
        ignore_sliver_differences=True,
    )


# --- pack ------------------------------------------------------------------


def test_pack_text_labels_every_component() -> None:
    bins = gf.pack(
        [_rect(10, 4)],
        spacing=2,
        text=partial(gf.components.text, size=2),
        text_prefix="R",
        text_anchors=("nc", "sw"),
        text_offsets=((0, 1), (0, -3)),
    )
    assert _boxes(bins[0]) == [
        (1.01, 1.01, 11.01, 5.01),
        (6.01, 6.01, 8.61, 8.01),
        (1.01, -1.99, 3.61, 0.01),
    ]


def test_pack_rotation_and_text_transform() -> None:
    bins = gf.pack(
        [_rect(10, 4)],
        spacing=2,
        rotation=90,
        text=partial(gf.components.text, size=2),
        text_mirror=True,
        text_rotation=90,
    )
    assert _boxes(bins[0]) == [(1.01, 1.01, 5.01, 11.01), (1.01, 5.21, 3.01, 6.01)]


def test_pack_rotation_no_overlap() -> None:
    rect = _rect(20, 2)
    for rotation in (0, 90, 270):
        (packed,) = gf.pack([rect] * 4, rotation=rotation, spacing=1)
        boxes = _boxes(packed)
        assert len(boxes) == 4
        for i, a in enumerate(boxes):
            for b in boxes[i + 1 :]:
                overlaps = min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(
                    a[1], b[1]
                )
                assert not overlaps, f"rotation={rotation}: {a} overlaps {b}"

    # Rotated 20x2 -> 2x20: fits max_size=(10, 25), exceeds max_size=(25, 10).
    (packed,) = gf.pack([rect], rotation=90, spacing=1, max_size=(10, 25))
    assert len(packed.insts) == 1
    with pytest.raises(ValueError, match="pack\\(\\) failed"):
        gf.pack([rect], rotation=90, spacing=1, max_size=(25, 10))


def test_pack_port_suffix_and_max_size() -> None:
    bins = gf.pack(
        [gf.components.straight(length=5)],
        add_ports_prefix=False,
        add_ports_suffix=True,
    )
    assert sorted(p.name for p in bins[0].ports) == ["o1_0", "o2_0"]
    with pytest.raises(ValueError, match="pack\\(\\) failed"):
        gf.pack([_rect(50, 5)], max_size=(40, None))


def test_pack_csvpath(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "p.csv"
    bins = gf.pack([_rect(10, 4), _rect(3, 3)], spacing=2, csvpath=str(path))
    assert _boxes(bins[0]) == [(1.01, 1.01, 11.01, 5.01), (1.01, 7.01, 4.01, 10.01)]
    rows = path.read_text().strip().splitlines()
    assert rows[0] == "name,x,y,w,h"
    assert [r.split(",")[1:] for r in rows[1:]] == [
        ["0", "0", "1200", "600"],
        ["0", "600", "500", "500"],
    ]


# --- grid ------------------------------------------------------------------

_SIZES = [(2, 8), (12, 2), (4, 4), (6, 6), (3, 1)]


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {},
            [
                (7.5, 2.5, 9.5, 10.5),
                (19.5, 5.5, 31.5, 7.5),
                (40.5, 4.5, 44.5, 8.5),
                (56.5, 3.5, 62.5, 9.5),
                (75.0, 6.0, 78.0, 7.0),
            ],
        ),
        (
            {"flex": True},
            [
                (5.0, 5.0, 7.0, 13.0),
                (12.0, 8.0, 24.0, 10.0),
                (29.0, 7.0, 33.0, 11.0),
                (38.0, 6.0, 44.0, 12.0),
                (49.0, 8.5, 52.0, 9.5),
            ],
        ),
        (
            {"shape": (2, 3), "flex": True},
            [
                (-1.0, 5.0, 1.0, 13.0),
                (8.0, 8.0, 20.0, 10.0),
                (25.0, 7.0, 29.0, 11.0),
                (-3.0, 18.0, 3.0, 24.0),
                (12.5, 20.5, 15.5, 21.5),
            ],
        ),
        (
            {"shape": (2, 3), "align_x": "xmin", "align_y": "ymax"},
            [
                (0.0, -1.5, 2.0, 6.5),
                (17.0, 4.5, 29.0, 6.5),
                (34.0, 2.5, 38.0, 6.5),
                (0.0, 13.5, 6.0, 19.5),
                (17.0, 18.5, 20.0, 19.5),
            ],
        ),
        (
            {"rotation": 90, "mirror": True, "spacing": (2, 3)},
            [
                (1.0, 6.5, 9.0, 8.5),
                (14.0, 1.5, 16.0, 13.5),
                (23.0, 5.5, 27.0, 9.5),
                (32.0, 4.5, 38.0, 10.5),
                (44.5, 6.0, 45.5, 9.0),
            ],
        ),
    ],
)
def test_grid_matches_gdsfactory(
    kwargs: dict[str, object], expected: list[_Box]
) -> None:
    assert _boxes(gf.grid([_rect(*s) for s in _SIZES], **kwargs)) == expected


def test_grid_shape_too_small() -> None:
    with pytest.raises(ValueError, match="must be bigger"):
        gf.grid([_rect(*s) for s in _SIZES], shape=(2, 2))


def test_grid_with_text_labels() -> None:
    c = gf.grid_with_text(
        [_rect(*s) for s in _SIZES[:2]],
        labels=["A", "B"],
        text_mirror=True,
        text_rotation=90,
    )
    assert _boxes(c) == [
        (7.5, 2.5, 9.5, 10.5),
        (19.5, 5.5, 31.5, 7.5),
        (-41.5, -43.5, 8.5, 6.5),
        (-24.5, -43.5, 25.5, 6.5),
    ]
    with pytest.raises(ValueError, match="must match"):
        gf.grid_with_text([_rect(*s) for s in _SIZES[:2]], labels=["A"])


# --- simulation_settings ---------------------------------------------------


def test_material_overrides_and_range() -> None:
    assert si(1.55) == pytest.approx(3.4752099249999997)
    assert si(1.55, wavelengths=[1, 2], refractive_index=[3, 4]) == pytest.approx(3.55)
    assert sio2(1.55) > 1.4
    assert sin(1.55) > 1.9
    with pytest.raises(ValueError, match="below the interpolation range"):
        si(0.5, wavelengths=[0.6, 2.0], refractive_index=[3, 4])


# --- add_pins --------------------------------------------------------------


@pytest.mark.parametrize(
    ("yaml_format", "prefix"), [(False, "settings={"), (True, "length: 10")]
)
def test_settings_label_reads_the_reference_cell(
    yaml_format: bool, prefix: str
) -> None:
    c = gf.Component()
    ref = c << gf.components.straight(length=10)
    ref.dmove((5, 3))
    add_settings_label(c, ref, layer_label=(202, 0), with_yaml_format=yaml_format)
    (label,) = [lab for lab in c.labels() if lab[3:] == (202, 0)]
    text, x, y = label[:3]
    assert text.startswith(prefix)
    assert "length" in text
    assert (x, y) == (10.0, 3.0)


def test_electrical_pin_type_warns_removed() -> None:
    c = gf.Component()
    c.add_polygon([(0, 0), (10, 0), (10, 10), (0, 10)], layer=(49, 0))
    c.add_port(
        name="e1",
        center=(10, 5),
        width=10,
        orientation=0,
        layer=(49, 0),
        port_type="electrical",
    )
    with pytest.warns(GdsfDivergenceWarning, match="pin_type"):
        add_electrical_pins(c, pin_type="RF")


# --- functions -------------------------------------------------------------


def _exclusion_case() -> gf.Component:
    c = gf.Component()
    c.add_polygon([(0, 0), (2, 0), (2, 2), (0, 2)], layer=(1, 0))
    c.add_polygon([(2, 0), (5, 0), (5, 2), (2, 2)], layer=(1, 0))
    c.add_polygon([(10, 0), (12, 0), (12, 2), (10, 2)], layer=(1, 0))
    c.add_polygon([(5.5, 3), (7, 3), (7, 4), (5.5, 4)], layer=(1, 0))
    c.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(2, 0))
    return c


def _bboxes(
    c: gf.Component, layer: tuple[int, int]
) -> list[tuple[float, float, float, float]]:
    flat = gf.Component()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flat.add_ref(c)
        flat.flatten()
    out = []
    for poly in flat.polygons(layer):
        xs = [round(x, 3) for x, _ in poly]
        ys = [round(y, 3) for _, y in poly]
        out.append((min(xs), min(ys), max(xs), max(ys)))
    return sorted(out)


def test_remove_shapes_near_exclusion_whole_shapes() -> None:
    out = remove_shapes_near_exclusion(_exclusion_case(), (1, 0), (2, 0))
    # The two touching rectangles merge into one shape, which the halo hits.
    assert _bboxes(out, (1, 0)) == [(5.5, 3.0, 7.0, 4.0), (10.0, 0.0, 12.0, 2.0)]
    assert len(_bboxes(out, (2, 0))) == 1


def test_remove_shapes_near_exclusion_clips() -> None:
    out = remove_shapes_near_exclusion(
        _exclusion_case(), (1, 0), (2, 0), remove_entire_shapes=False
    )
    assert _bboxes(out, (1, 0)) == [
        (3.0, 0.0, 5.0, 2.0),
        (5.5, 3.0, 7.0, 4.0),
        (10.0, 0.0, 12.0, 2.0),
    ]


@pytest.mark.parametrize(("flatten", "kept"), [(True, []), (False, [(0, 0, 1, 1)])])
def test_remove_shapes_near_exclusion_flatten(flatten: bool, kept: list[_Box]) -> None:
    sub = gf.Component()
    sub.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(1, 0))
    c = gf.Component()
    c.add_ref(sub)
    c.add_polygon([(0, 0), (3, 0), (3, 3), (0, 3)], layer=(2, 0))
    c.add_polygon([(4, 0), (5, 0), (5, 1), (4, 1)], layer=(1, 0))
    out = remove_shapes_near_exclusion(c, (1, 0), (2, 0), flatten=flatten)
    assert _bboxes(out, (1, 0)) == [tuple(float(v) for v in b) for b in kept]


def test_get_polygons_smooth_warns_removed() -> None:
    with pytest.warns(GdsfDivergenceWarning, match="smooth"):
        get_polygons(gf.components.straight(), smooth=0.1)


# --- path ------------------------------------------------------------------


@pytest.mark.parametrize("arg", ["all_angle", "register_cross_section"])
def test_extrude_removed_args_warn(arg: str) -> None:
    p = gf.path.straight(length=5)
    with pytest.warns(GdsfDivergenceWarning, match=arg):
        gf.path.extrude(p, cross_section="strip", **{arg: True})
