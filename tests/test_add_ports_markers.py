"""gdsfactory's marker port readers: `add_ports_from_markers_center`,
`add_ports_from_markers_inside`, `add_ports_from_boxes` and
`add_ports_from_markers_square`, argument by argument.

Every expected value is gdsfactory 9.51's, run on the same layouts (markers on
(2, 0) over a (1, 0) core spanning x 0..100, y -10..10). gdsfactory 9.51's
`add_ports_from_boxes` reads box shapes; gdsfactory10 reads axis-aligned rectangles.
gdsfactory 9.51's `add_ports_from_markers_square` raises before adding a port,
so its expected values are the ones its code describes."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import TYPE_CHECKING

import gdsfactory as gf
import pytest
from gdsfactory import add_ports as ap
from gdsfactory._migration import GdsfDivergenceWarning

if TYPE_CHECKING:
    from collections.abc import Sequence

    import gdsfactory.typings as gt


@pytest.fixture(autouse=True)
def _divergence_is_an_error() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("error", GdsfDivergenceWarning)
        yield


_Box = tuple[float, float, float, float]


def _rect(
    component: gf.Component,
    box: _Box,
    layer: gt.LayerSpec,
) -> None:
    x0, y0, x1, y1 = box
    component.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=layer)


MARKERS = [(99, -1, 100, 1), (40, 9, 42, 10), (0, -0.25, 0.2, 0.25), (50, -10, 51, -9)]
TOL = [(98, -0.5, 99.95, 0.5)]
TALL = [(60, -1, 61, 1)]
WIDE = [(20, 2, 22, 3)]
SQ = [(70, -0.5, 71, 0.5), (20, -0.5, 21, 0.5), (99, 9, 100, 10)]
SQ_TALL = SQ + TALL
AREA = [(60, -1, 61, 1), (30, -0.1, 30.1, 0.1), (10, -5, 15, 5)]
BIG = [(10, -9, 90, 9)]
DUP = [*MARKERS, (99, -1, 100, 1)]

FUNCTIONS = {
    "C": ap.add_ports_from_markers_center,
    "I": ap.add_ports_from_markers_inside,
    "B": ap.add_ports_from_boxes,
}


def _fixture(markers: Sequence[_Box] = MARKERS) -> gf.Component:
    component = gf.Component()
    _rect(component, (0, -10, 100, 10), (1, 0))
    for marker in markers:
        _rect(component, marker, (2, 0))
    return component


def _ports(component: gf.Component) -> list[list[str | float | list[int]]]:
    """`[name, x, y, orientation, width, port_type, layer]` per port, in order."""
    return [
        [
            port.name,
            round(float(port.center[0]), 4),
            round(float(port.center[1]), 4),
            float(port.orientation),
            round(float(port.width), 4),
            str(port.port_type),
            list(gf.get_layer_tuple(port.layer)),
        ]
        for port in component.ports
    ]


# (function, markers, kwargs) -> gdsfactory 9.51's ports and printed output.
CASES = {
    "center": (
        "C",
        MARKERS,
        {},
        {
            "ports": [
                ["o1", 0.1, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 9.5, 90.0, 2.0, "optical", [2, 0]],
                ["o3", 99.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -9.5, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "center_norename": (
        "C",
        MARKERS,
        {"auto_rename_ports": False},
        {
            "ports": [
                ["o3", 0.1, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 9.5, 90.0, 2.0, "optical", [2, 0]],
                ["o1", 99.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -9.5, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "center_inside": (
        "C",
        MARKERS,
        {"inside": True},
        {
            "ports": [
                ["o1", 0.0, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 10.0, 90.0, 2.0, "optical", [2, 0]],
                ["o3", 100.0, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -10.0, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "inside_fn": (
        "I",
        MARKERS,
        {},
        {
            "ports": [
                ["o1", 0.0, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 10.0, 90.0, 2.0, "optical", [2, 0]],
                ["o3", 100.0, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -10.0, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "center_electrical": (
        "C",
        MARKERS,
        {"port_type": "electrical"},
        {
            "ports": [
                ["e1", 0.1, 0.0, 180.0, 0.5, "electrical", [2, 0]],
                ["e2", 41.0, 9.5, 90.0, 2.0, "electrical", [2, 0]],
                ["e3", 99.5, 0.0, 0.0, 2.0, "electrical", [2, 0]],
                ["e4", 50.5, -9.5, 270.0, 1.0, "electrical", [2, 0]],
            ]
        },
    ),
    "center_prefix_empty": (
        "C",
        MARKERS,
        {"port_name_prefix": ""},
        {
            "ports": [
                ["o1", 0.1, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 9.5, 90.0, 2.0, "optical", [2, 0]],
                ["o3", 99.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -9.5, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "center_prefix_p": (
        "C",
        MARKERS,
        {"port_name_prefix": "p", "auto_rename_ports": False},
        {
            "ports": [
                ["p3", 0.1, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["p2", 41.0, 9.5, 90.0, 2.0, "optical", [2, 0]],
                ["p1", 99.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["p4", 50.5, -9.5, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "center_pew": (
        "C",
        MARKERS,
        {"pin_extra_width": 0.1},
        {
            "ports": [
                ["o1", 0.1, 0.0, 180.0, 0.3, "optical", [2, 0]],
                ["o2", 41.0, 9.5, 90.0, 1.8, "optical", [2, 0]],
                ["o3", 99.5, 0.0, 0.0, 1.8, "optical", [2, 0]],
                ["o4", 50.5, -9.5, 270.0, 0.8, "optical", [2, 0]],
            ]
        },
    ),
    "boxes": (
        "B",
        MARKERS,
        {},
        {
            "ports": [
                ["o1", 0.1, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 9.5, 90.0, 2.0, "optical", [2, 0]],
                ["o3", 99.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -9.5, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "boxes_inside": (
        "B",
        MARKERS,
        {"inside": True},
        {
            "ports": [
                ["o1", 0.0, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 10.0, 90.0, 2.0, "optical", [2, 0]],
                ["o3", 100.0, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -10.0, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "boxes_opposite": (
        "B",
        MARKERS,
        {"inside": True, "use_opposite_side": True},
        {
            "ports": [
                ["o1", 0.2, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 9.0, 90.0, 2.0, "optical", [2, 0]],
                ["o3", 99.0, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -9.0, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "boxes_opposite_no_inside": (
        "B",
        MARKERS,
        {"use_opposite_side": True},
        {
            "ports": [
                ["o1", 0.1, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 9.5, 90.0, 2.0, "optical", [2, 0]],
                ["o3", 99.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -9.5, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "boxes_pew": (
        "B",
        MARKERS,
        {"pin_extra_width": 0.1},
        {
            "ports": [
                ["o1", 0.1, 0.0, 180.0, 0.4, "optical", [2, 0]],
                ["o2", 41.0, 9.5, 90.0, 1.9, "optical", [2, 0]],
                ["o3", 99.5, 0.0, 0.0, 1.9, "optical", [2, 0]],
                ["o4", 50.5, -9.5, 270.0, 0.9, "optical", [2, 0]],
            ]
        },
    ),
    "boxes_electrical": (
        "B",
        MARKERS,
        {"port_type": "electrical"},
        {
            "ports": [
                ["e1", 0.1, 0.0, 180.0, 0.5, "electrical", [2, 0]],
                ["e2", 41.0, 9.5, 90.0, 2.0, "electrical", [2, 0]],
                ["e3", 99.5, 0.0, 0.0, 2.0, "electrical", [2, 0]],
                ["e4", 50.5, -9.5, 270.0, 1.0, "electrical", [2, 0]],
            ]
        },
    ),
    "boxes_norename": (
        "B",
        MARKERS,
        {"auto_rename_ports": False},
        {
            "ports": [
                ["o3", 0.1, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 9.5, 90.0, 2.0, "optical", [2, 0]],
                ["o1", 99.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -9.5, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "tol_default": (
        "C",
        TOL,
        {},
        {"ports": [["o1", 98.975, 0.0, 0.0, 1.0, "optical", [2, 0]]]},
    ),
    "tol_small": (
        "C",
        TOL,
        {"tol": 0.01},
        {"ports": [["o1", 98.975, 0.0, 270.0, 1.95, "optical", [2, 0]]]},
    ),
    "boxes_tol_small": (
        "B",
        TOL,
        {"tol": 0.01},
        {"ports": [["o1", 98.975, 0.0, 270.0, 1.95, "optical", [2, 0]]]},
    ),
    "tall": (
        "C",
        TALL,
        {},
        {"ports": [["o1", 60.5, 0.0, 0.0, 2.0, "optical", [2, 0]]]},
    ),
    "tall_xcenter": (
        "C",
        TALL,
        {"xcenter": 70},
        {"ports": [["o1", 60.5, 0.0, 180.0, 2.0, "optical", [2, 0]]]},
    ),
    "tall_xcenter0": (
        "C",
        TALL,
        {"xcenter": 0},
        {"ports": [["o1", 60.5, 0.0, 0.0, 2.0, "optical", [2, 0]]]},
    ),
    "wide": (
        "C",
        WIDE,
        {},
        {"ports": [["o1", 21.0, 2.5, 90.0, 2.0, "optical", [2, 0]]]},
    ),
    "wide_ycenter": (
        "C",
        WIDE,
        {"ycenter": 5},
        {"ports": [["o1", 21.0, 2.5, 270.0, 2.0, "optical", [2, 0]]]},
    ),
    "boxes_tall_xcenter": (
        "B",
        TALL,
        {"xcenter": 70},
        {"ports": [["o1", 60.5, 0.0, 180.0, 2.0, "optical", [2, 0]]]},
    ),
    "tall_short_side": (
        "C",
        TALL,
        {"ports_on_short_side": True},
        {"ports": [["o1", 60.5, 0.0, 270.0, 1.0, "optical", [2, 0]]]},
    ),
    "boxes_tall_short_side": (
        "B",
        TALL,
        {"ports_on_short_side": True},
        {"ports": [["o1", 60.5, 0.0, 270.0, 1.0, "optical", [2, 0]]]},
    ),
    "squares": (
        "C",
        SQ,
        {},
        {
            "ports": [
                ["o1", 20.5, 0.0, 180.0, 1.0, "optical", [2, 0]],
                ["o2", 99.5, 9.5, 0.0, 1.0, "optical", [2, 0]],
                ["o3", 70.5, 0.0, 0.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "boxes_squares": (
        "B",
        SQ,
        {},
        {
            "ports": [
                ["o1", 20.5, 0.0, 180.0, 1.0, "optical", [2, 0]],
                ["o2", 99.5, 9.5, 0.0, 1.0, "optical", [2, 0]],
                ["o3", 70.5, 0.0, 0.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
    "squares_skip": (
        "C",
        SQ_TALL,
        {"skip_square_ports": True, "debug": True},
        {
            "ports": [["o1", 60.5, 0.0, 0.0, 2.0, "optical", [2, 0]]],
            "stdout": "skipping square port at (1.0, 1.0)\n"
            "skipping square port at (1.0, 1.0)\n"
            "skipping square port at (1.0, 1.0)\n",
        },
    ),
    "squares_skip_nodebug": (
        "C",
        SQ_TALL,
        {"skip_square_ports": True},
        {"ports": [["o1", 60.5, 0.0, 0.0, 2.0, "optical", [2, 0]]]},
    ),
    "area_min": (
        "C",
        AREA,
        {"min_pin_area_um2": 0.5, "debug": True},
        {
            "ports": [
                ["o1", 12.5, 0.0, 180.0, 10.0, "optical", [2, 0]],
                ["o2", 60.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
            ],
            "stdout": "skipping port at (0.1, 0.2) with min_pin_area_um2 "
            "0.020000000000000004\n",
        },
    ),
    "area_max": (
        "C",
        AREA,
        {"max_pin_area_um2": 10},
        {
            "ports": [
                ["o1", 30.05, 0.0, 180.0, 0.2, "optical", [2, 0]],
                ["o2", 60.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
            ]
        },
    ),
    "boxes_area": (
        "B",
        AREA,
        {"min_pin_area_um2": 0.5, "max_pin_area_um2": 10},
        {"ports": [["o1", 60.5, 0.0, 0.0, 2.0, "optical", [2, 0]]]},
    ),
    "boxes_default_max": (
        "B",
        BIG,
        {},
        {"ports": [["o1", 50.0, 0.0, 270.0, 80.0, "optical", [2, 0]]]},
    ),
    "dup": (
        "C",
        DUP,
        {},
        {
            "ports": [
                ["o1", 0.1, 0.0, 180.0, 0.5, "optical", [2, 0]],
                ["o2", 41.0, 9.5, 90.0, 2.0, "optical", [2, 0]],
                ["o3", 99.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
                ["o4", 50.5, -9.5, 270.0, 1.0, "optical", [2, 0]],
            ]
        },
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_marker_ports_match_gdsfactory(
    case: str, capsys: pytest.CaptureFixture[str]
) -> None:
    function, markers, kwargs, expected = CASES[case]
    component = _fixture(markers)
    FUNCTIONS[function](component, pin_layer=(2, 0), **kwargs)
    assert _ports(component) == expected["ports"]
    assert capsys.readouterr().out == expected.get("stdout", "")


def test_no_pin_layer_warns_and_leaves_the_component() -> None:
    component = _fixture([])
    with pytest.warns(UserWarning, match=r"no pin layer \(2, 0\) found"):
        ap.add_ports_from_markers_center(component, pin_layer=(2, 0))
    assert _ports(component) == []


def _with_port(name: str, **kwargs: object) -> gf.Component:
    component = _fixture()
    port: dict[str, object] = dict(
        center=(99.5, 0), width=2, orientation=0, layer=(1, 0)
    )
    port.update(kwargs)
    component.add_port(name, port_type="optical", **port)
    return component


# An existing port named like a new one, or at the same place facing the same
# way (whatever its width or layer), is refused, as gdsfactory 9.51 refuses it.
COLLISIONS = {
    "collide_name": (
        "o1",
        {},
        {},
        "port 'o1' already in ['o1', 'o3', 'o2']. You can pass a port_name_prefix to add it with a different name.",
    ),
    "collide_port": (
        "zz",
        {},
        {},
        "port 'o1' already in ['zz', 'o3', 'o2']. You can pass a port_name_prefix to add it with a different name.",
    ),
    "collide_prefix": (
        "o1",
        {},
        {"port_name_prefix": "m", "auto_rename_ports": False},
        "port 'm1' already in ['o1', 'm3', 'm2']. You can pass a port_name_prefix to add it with a different name.",
    ),
    "collide_width_layer": (
        "zz",
        {"width": 1, "layer": (3, 0)},
        {},
        "port 'o1' already in ['zz', 'o3', 'o2']. You can pass a port_name_prefix to add it with a different name.",
    ),
}


@pytest.mark.parametrize("case", list(COLLISIONS))
def test_collisions_raise_as_gdsfactory(case: str) -> None:
    name, port_kwargs, kwargs, message = COLLISIONS[case]
    component = _with_port(name, **port_kwargs)
    with pytest.raises(ValueError) as error:
        ap.add_ports_from_markers_center(component, pin_layer=(2, 0), **kwargs)
    assert str(error.value) == message


def test_same_place_other_orientation_is_added_and_renamed() -> None:
    component = _with_port("zz", orientation=90)
    ap.add_ports_from_markers_center(component, pin_layer=(2, 0))
    assert _ports(component) == [
        ["o3", 99.5, 0.0, 90.0, 2.0, "optical", [1, 0]],
        ["o1", 0.1, 0.0, 180.0, 0.5, "optical", [2, 0]],
        ["o2", 41.0, 9.5, 90.0, 2.0, "optical", [2, 0]],
        ["o4", 99.5, 0.0, 0.0, 2.0, "optical", [2, 0]],
        ["o5", 50.5, -9.5, 270.0, 1.0, "optical", [2, 0]],
    ]


def test_boxes_renames_existing_ports_without_markers() -> None:
    component = gf.Component()
    component.add_port(
        "zz", center=(5, 0), width=1, orientation=0, layer=(1, 0), port_type="optical"
    )
    ap.add_ports_from_boxes(component, pin_layer=(2, 0))
    assert _ports(component) == [["o1", 5.0, 0.0, 0.0, 1.0, "optical", [1, 0]]]


@gf.cell
def _marked_child() -> gf.Component:
    component = gf.Component()
    _rect(component, (0, -0.25, 0.2, 0.25), (2, 0))
    _rect(component, (0, -0.25, 10, 0.25), (1, 0))
    return component


def test_markers_are_read_through_the_hierarchy() -> None:
    top = gf.Component()
    top << _marked_child()
    ap.add_ports_from_markers_center(top, pin_layer=(2, 0))
    assert _ports(top) == [["o1", 0.1, 0.0, 180.0, 0.5, "optical", [2, 0]]]


# -- auto_detect_port_layer ---------------------------------------------------
# A (1, 0) core 0..10 x -0.25..0.25 in a (111, 0) cladding, pin markers on
# (1, 10) at both ends, asked for port_layer (5, 0), which has no geometry.


def _auto_detect(
    extra: Sequence[tuple[_Box, tuple[int, int]]] = (),
    function: str = "C",
    port_layer: tuple[int, int] = (5, 0),
    **kwargs: object,
) -> list[list[int]]:
    component = gf.Component()
    _rect(component, (0, -0.25, 10, 0.25), (1, 0))
    _rect(component, (-1, -3, 11, 3), (111, 0))
    _rect(component, (0, -0.25, 0.2, 0.25), (1, 10))
    _rect(component, (9.8, -0.25, 10, 0.25), (1, 10))
    for box, layer in extra:
        _rect(component, box, layer)
    FUNCTIONS[function](
        component,
        pin_layer=(1, 10),
        port_layer=port_layer,
        auto_detect_port_layer=True,
        **kwargs,
    )
    return [list(gf.get_layer_tuple(port.layer)) for port in component.ports]


AUTO_DETECT = {
    "ad_center": ((), "C", (5, 0), {"inside": False}, [[5, 0], [5, 0]]),
    "ad_inside": ((), "C", (5, 0), {"inside": True}, [[1, 0], [1, 0]]),
    "ad_extra3": (
        (((9, -0.25, 10, 0.25), (3, 0)),),
        "C",
        (5, 0),
        {"inside": True},
        [[1, 0], [3, 0]],
    ),
    "ad_extra34": (
        (((9, -0.25, 10, 0.25), (3, 0)), ((9.5, -0.25, 10, 0.25), (4, 0))),
        "C",
        (5, 0),
        {"inside": True},
        [[1, 0], [4, 0]],
    ),
    "ad_inside_fn": ((), "I", (5, 0), {}, [[1, 0], [1, 0]]),
    "ad_default_hit": ((), "C", (1, 0), {"inside": True}, [[1, 0], [1, 0]]),
    "ad_width_mismatch": (
        (((9, -1, 10, 1), (3, 0)),),
        "C",
        (5, 0),
        {"inside": True},
        [[1, 0], [1, 0]],
    ),
}


@pytest.mark.parametrize("case", list(AUTO_DETECT))
def test_auto_detect_port_layer_matches_gdsfactory(case: str) -> None:
    extra, function, port_layer, kwargs, expected = AUTO_DETECT[case]
    assert _auto_detect(extra, function, port_layer, **kwargs) == expected


# -- add_ports_from_markers_square ----------------------------------------------
# gdsfactory 9.51 raises AttributeError here; these are the values its code
# describes: square markers only, centred, facing `orientation`.


def test_square_markers_face_the_given_orientation() -> None:
    component = gf.Component()
    _rect(component, (0, 0, 1, 1), (2, 0))
    _rect(component, (5, 0, 7, 1), (2, 0))
    _rect(component, (10, 0, 12, 2), (2, 0))
    ap.add_ports_from_markers_square(
        component, pin_layer=(2, 0), port_layer=(1, 0), orientation=180
    )
    assert _ports(component) == [
        ["o1", 0.5, 0.5, 180.0, 1.0, "optical", [1, 0]],
        ["o3", 11.0, 1.0, 180.0, 2.0, "optical", [1, 0]],
    ]


def test_square_names_area_and_extra_width() -> None:
    component = gf.Component()
    _rect(component, (0, 0, 1, 1), (2, 0))
    _rect(component, (10, 0, 12, 2), (2, 0))
    _rect(component, (20, 0, 40, 20), (2, 0))
    ap.add_ports_from_markers_square(
        component,
        pin_layer=(2, 0),
        min_pin_area_um2=2,
        max_pin_area_um2=100,
        pin_extra_width=0.1,
        port_names=["a", "b", "c"],
        port_type="electrical",
    )
    assert _ports(component) == [["b", 11.0, 1.0, 90.0, 1.8, "optical", [2, 0]]]


def test_square_prefix_follows_port_type() -> None:
    component = gf.Component()
    _rect(component, (0, 0, 1, 1), (2, 0))
    ap.add_ports_from_markers_square(
        component, pin_layer=(2, 0), port_type="electrical"
    )
    assert [port.name for port in component.ports] == ["e1"]
