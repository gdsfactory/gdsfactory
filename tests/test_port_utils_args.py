"""gdsfactory's port renamers and selectors: `function`, the `select_ports_*`
selectors and the `select_ports` criteria they forward as `**kwargs`.

Expected names are gdsfactory 9.51's, run on the same heater: optical `o1`/`o2`
on (1, 0) and electrical `l_e1`..`l_e4`/`r_e1`..`r_e4` on (49, 0)."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from typing import Any

import gdsfactory as gf
import pytest
from gdsfactory import port as P
from gdsfactory._migration import GdsfDivergenceWarning


@pytest.fixture(autouse=True)
def _divergence_is_an_error() -> Iterator[Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("error", GdsfDivergenceWarning)
        yield


def _heater() -> Any:
    return gf.components.straight_heater_metal()


def _ports() -> Any:
    return {port.name: port for port in _heater().ports}


def _names(component: gf.Component) -> list[Any]:
    return [port.name for port in component.ports]


# -- selectors ---------------------------------------------------------------


def test_select_ports_optical_keeps_only_optical_ports() -> None:
    # gdsfactory9's `partial(select_ports, port_type="optical")`; gdsfactory10's
    # selected every port.
    assert [p.name for p in P.select_ports_optical(_heater().ports)] == ["o1", "o2"]


def test_select_ports_placement_keeps_only_placement_ports() -> None:
    assert P.select_ports_placement(_heater().ports) == []


@pytest.mark.parametrize("function", ["select_ports_list", "get_ports_list"])
def test_select_ports_list_forwards_port_type_and_layer(
    function: Callable[..., Any],
) -> None:
    select = getattr(P, function)
    assert [p.name for p in select(_heater().ports, port_type="optical")] == [
        "o1",
        "o2",
    ]
    assert [
        p.name for p in select(_heater().ports, port_type="electrical", orientation=90)
    ] == [
        "l_e2",
        "r_e2",
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [p.name for p in select(_heater().ports, layer=(1, 0))] == ["o1", "o2"]
        assert len(select(_heater().ports, layers_excluded=[(1, 0)])) == 8


# -- auto_rename_ports ---------------------------------------------------------

UPSTREAM_CLOCKWISE = ["o1", "o2", "e1", "e3", "e5", "e8", "e2", "e4", "e6", "e7"]


def test_auto_rename_ports_matches_gdsfactory_and_keeps_port_order() -> None:
    # gdsfactory10's renamed copy listed the ports in renamed order (e1..e8), so the
    # heater's l_e3 came out as e3 where gdsfactory names it e5.
    assert _names(P.auto_rename_ports(_heater())) == UPSTREAM_CLOCKWISE


def test_auto_rename_ports_counter_clockwise_renames_counter_clockwise() -> None:
    # The partial carried `function="ccw"`, which was ignored: it renamed clockwise.
    assert _names(P.auto_rename_ports_counter_clockwise(_heater())) == [
        "o2",
        "o1",
        "e5",
        "e4",
        "e1",
        "e7",
        "e6",
        "e3",
        "e2",
        "e8",
    ]


def test_auto_rename_ports_orientation_names_by_side() -> None:
    assert _names(P.auto_rename_ports_orientation(_heater())) == [
        "oW0",
        "oE0",
        "eW0",
        "eN0",
        "eE0",
        "eS0",
        "eW1",
        "eN1",
        "eE1",
        "eS1",
    ]


def test_auto_rename_ports_function() -> None:
    assert _names(
        P.auto_rename_ports(_heater(), function=P._rename_ports_clockwise_top_right)
    ) == [
        "o2",
        "o1",
        "e5",
        "e7",
        "e1",
        "e4",
        "e6",
        "e8",
        "e2",
        "e3",
    ]


def test_auto_rename_ports_selectors() -> None:
    # `None` skips a group; a selector picks it.
    names = _names(P.auto_rename_ports(_heater(), select_ports_electrical=None))
    assert names == [
        "o1",
        "o2",
        "l_e1",
        "l_e2",
        "l_e3",
        "l_e4",
        "r_e1",
        "r_e2",
        "r_e3",
        "r_e4",
    ]
    assert _names(P.auto_rename_ports_electrical(_heater())) == UPSTREAM_CLOCKWISE
    names = _names(
        P.auto_rename_ports(
            _heater(),
            select_ports_optical=None,
            select_ports_electrical=lambda ports, **kw: P.select_ports(
                ports, prefix="l_", **kw
            ),
        )
    )
    assert names == ["o1", "o2", "e1", "e2", "e3", "e4", "r_e1", "r_e2", "r_e3", "r_e4"]


def test_auto_rename_ports_port_type_uses_prefix() -> None:
    assert _names(
        P.auto_rename_ports(_heater(), port_type="electrical", prefix="m")
    ) == [
        "o1",
        "o2",
        "m1",
        "m3",
        "m5",
        "m8",
        "m2",
        "m4",
        "m6",
        "m7",
    ]


def test_auto_rename_ports_layers_excluded() -> None:
    names = _names(P.auto_rename_ports(_heater(), layers_excluded=[(49, 0)]))
    assert names == [
        "o1",
        "o2",
        "l_e1",
        "l_e2",
        "l_e3",
        "l_e4",
        "r_e1",
        "r_e2",
        "r_e3",
        "r_e4",
    ]


def test_auto_rename_ports_forwards_select_ports_criteria() -> None:
    # gdsfactory hands `orientation=0` to every selector: only the
    # east-facing o2/l_e3/r_e3 are renamed (o2 becomes a second `o1`).
    assert _names(P.auto_rename_ports(_heater(), orientation=0)) == [
        "o1",
        "o1",
        "l_e1",
        "l_e2",
        "e1",
        "l_e4",
        "r_e1",
        "r_e2",
        "e2",
        "r_e4",
    ]


def test_auto_rename_ports_keeps_unspecified_as_optical() -> None:
    # gdsfactory10's documented divergence: an `unspecified` port counts as optical by
    # default; passing gdsfactory's `select_ports_optical` leaves it alone.
    @gf.cell
    def _unspecified() -> gf.Component:
        c = gf.Component("unspecified_ports")
        profile = gf.rect((49, 0), 10.0)
        c.add_port("e1", -5.0, 0.0, 180, profile)
        c.add_port("e2", 0.0, 5.0, 90, profile)
        c.add_port("e3", 5.0, 0.0, 0, profile)
        c.add_port("e4", 0.0, -5.0, 270, profile)
        return c

    c = _unspecified()
    assert {p.port_type for p in c.ports} == {"unspecified"}
    assert _names(P.auto_rename_ports(c)) == ["o1", "o2", "o3", "o4"]
    assert _names(
        P.auto_rename_ports(c, select_ports_optical=P.select_ports_optical)
    ) == [
        "e1",
        "e2",
        "e3",
        "e4",
    ]


# -- rename_ports_by_orientation ----------------------------------------------


def test_rename_ports_by_orientation_matches_gdsfactory() -> None:
    assert _names(P.rename_ports_by_orientation(_heater())) == [
        "oW1",
        "oE1",
        "oW0",
        "oN0",
        "oE0",
        "oS0",
        "oW2",
        "oN1",
        "oE2",
        "oS1",
    ]


def test_rename_ports_by_orientation_honours_select_ports() -> None:
    # gdsfactory10 ignored `select_ports` and renamed every port.
    c = P.rename_ports_by_orientation(
        _heater(), select_ports=P.select_ports_electrical, prefix="e"
    )
    assert _names(c) == [
        "o1",
        "o2",
        "eW0",
        "eN0",
        "eE0",
        "eS0",
        "eW1",
        "eN1",
        "eE1",
        "eS1",
    ]


def test_rename_ports_by_orientation_function() -> None:
    c = P.rename_ports_by_orientation(
        _heater(), function=P._rename_ports_facing_side_ccw
    )
    assert _names(c) == [
        "oW1",
        "oE1",
        "oW2",
        "oN1",
        "oE2",
        "oS1",
        "oW0",
        "oN0",
        "oE0",
        "oS0",
    ]


def test_rename_ports_by_orientation_layers_excluded_and_port_type() -> None:
    expected = [
        "oW0",
        "oE0",
        "l_e1",
        "l_e2",
        "l_e3",
        "l_e4",
        "r_e1",
        "r_e2",
        "r_e3",
        "r_e4",
    ]
    assert (
        _names(P.rename_ports_by_orientation(_heater(), layers_excluded=[(49, 0)]))
        == expected
    )
    assert (
        _names(P.rename_ports_by_orientation(_heater(), port_type="optical"))
        == expected
    )


# -- layer/orientation names ---------------------------------------------------

UPSTREAM_LAYER_MAP = {
    "49_0_W0": "l_e1",
    "49_0_N0": "l_e2",
    "49_0_E0": "l_e3",
    "49_0_S0": "l_e4",
    "49_0_W1": "r_e1",
    "49_0_N1": "r_e2",
    "49_0_E1": "r_e3",
    "49_0_S1": "r_e4",
    "1_0_W0": "o1",
    "1_0_E0": "o2",
}


def test_map_ports_layer_to_orientation_numbers_each_layer() -> None:
    # gdsfactory10 numbered a direction across layers (1_0_E1, 49_0_E2, ...).
    assert P.map_ports_layer_to_orientation(_ports()) == UPSTREAM_LAYER_MAP


def test_map_ports_layer_to_orientation_forwards_select_ports_criteria() -> None:
    electrical = {k: v for k, v in UPSTREAM_LAYER_MAP.items() if k.startswith("49")}
    assert (
        P.map_ports_layer_to_orientation(_ports(), port_type="electrical") == electrical
    )
    assert P.map_ports_layer_to_orientation(_ports(), prefix="o") == {
        "1_0_W0": "o1",
        "1_0_E0": "o2",
    }


def test_auto_rename_ports_layer_orientation_names_by_layer() -> None:
    # gdsfactory10 named the ports `oE0`...; gdsfactory 9.51 carries its direction
    # buckets across layers (every port ends up `1_0_*`), gdsfactory10 numbers each
    # layer on its own, as `map_ports_layer_to_orientation`.
    c = P.auto_rename_ports_layer_orientation(_heater())
    assert dict(zip(_names(c), _names(_heater()))) == UPSTREAM_LAYER_MAP


def test_auto_rename_ports_layer_orientation_function() -> None:
    c = P.auto_rename_ports_layer_orientation(
        _heater(), function=P._rename_ports_clockwise
    )
    assert _names(c) == [
        "1_0_1",
        "1_0_2",
        "49_0_1",
        "49_0_3",
        "49_0_5",
        "49_0_8",
        "49_0_2",
        "49_0_4",
        "49_0_6",
        "49_0_7",
    ]


def test_map_ports_to_orientation_cw_and_ccw() -> None:
    assert P.map_ports_to_orientation_cw(_ports()) == {
        "W1": "o1",
        "E1": "o2",
        "W0": "l_e1",
        "N0": "l_e2",
        "E0": "l_e3",
        "S0": "l_e4",
        "W2": "r_e1",
        "N1": "r_e2",
        "E2": "r_e3",
        "S1": "r_e4",
    }
    assert P.map_ports_to_orientation_ccw(_ports()) == {
        "W1": "o1",
        "E1": "o2",
        "W2": "l_e1",
        "N1": "l_e2",
        "E2": "l_e3",
        "S1": "l_e4",
        "W0": "r_e1",
        "N0": "r_e2",
        "E0": "r_e3",
        "S0": "r_e4",
    }


def test_map_ports_to_orientation_function_and_criteria() -> None:
    assert P.map_ports_to_orientation_cw(_ports(), orientation=90) == {
        "N0": "l_e2",
        "N1": "r_e2",
    }
    assert P.map_ports_to_orientation_cw(
        _ports(), function=P._rename_ports_clockwise
    ) == {
        "1": "o1",
        "6": "o2",
        "2": "l_e1",
        "4": "l_e2",
        "7": "l_e3",
        "10": "l_e4",
        "3": "r_e1",
        "5": "r_e2",
        "8": "r_e3",
        "9": "r_e4",
    }
    assert P.map_ports_to_orientation_ccw(_ports(), port_type="optical") == {
        "W0": "o1",
        "E0": "o2",
    }


def test_map_ports_to_orientation_ccw_is_the_cw_partial() -> None:
    assert P.map_ports_to_orientation_ccw.func is P.map_ports_to_orientation_cw
    assert P.map_ports_to_orientation_ccw.keywords == {
        "function": P._rename_ports_facing_side_ccw
    }
