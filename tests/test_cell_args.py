"""Tests for the gdsfactory `@cell` arguments gdsfactory10 honours.

Expected values are gdsfactory 9.51's, from running the same cells there.
Runs under `just python-test`.
"""

import pathlib
import warnings
from collections.abc import Iterator

import gdsfactory as gf
import pytest


@pytest.fixture(autouse=True)
def _store(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))


def _two_ports(
    component: gf.Component, first: str = "o1", second: str = "o2"
) -> gf.Component:
    component.add_port(first, center=(0, 0), width=1, orientation=180, layer=(1, 0))
    component.add_port(second, center=(10, 0), width=1, orientation=0, layer=(1, 0))
    return component


def test_post_process_runs_in_order() -> None:
    order = []

    def first(c: gf.Component) -> None:
        order.append("first")
        c.info["pp"] = "first"
        c.add_polygon([(0, 0), (1, 0), (1, 1)], layer=(2, 0))

    def second(c: gf.Component) -> None:
        order.append("second")
        c.info["pp"] = "second"

    @gf.cell(post_process=[first, second])
    def processed() -> gf.Component:
        return gf.Component()

    c = processed()
    assert order == ["first", "second"]
    assert dict(c.info) == {"pp": "second"}
    assert len(c.get_polygons()) == 1


def test_post_process_runs_once_per_build() -> None:
    calls = []

    @gf.cell(post_process=[calls.append])
    def once(length: float = 1.0) -> gf.Component:
        return gf.Component()

    once()
    once()
    once(length=2.0)
    assert len(calls) == 2


def test_duplicate_port_names_raise() -> None:
    @gf.cell
    def duplicated() -> gf.Component:
        return _two_ports(gf.Component(), "o1", "o1")

    with pytest.raises(ValueError, match="Found duplicate port names: o1: 2"):
        duplicated()


def test_check_ports_false_keeps_duplicate_port_names() -> None:
    @gf.cell(check_ports=False)
    def duplicated() -> gf.Component:
        return _two_ports(gf.Component(), "o1", "o1")

    assert [p.name for p in duplicated().ports] == ["o1", "o1"]


def test_ports_definition_matching_passes() -> None:
    @gf.cell(ports={"left": ["o1"], "right": ["o2"]})
    def declared() -> gf.Component:
        return _two_ports(gf.Component())

    assert [p.name for p in declared().ports] == ["o1", "o2"]


def test_ports_definition_on_the_wrong_side_raises() -> None:
    @gf.cell(ports={"left": ["o2"], "right": ["o1"]})
    def swapped() -> gf.Component:
        return _two_ports(gf.Component())

    with pytest.raises(ValueError, match="defines ports, but they do not match"):
        swapped()


def test_ports_definition_without_check_ports_checks_names_only() -> None:
    @gf.cell(ports={"left": ["o2"], "right": ["o1"]}, check_ports=False)
    def swapped() -> gf.Component:
        return _two_ports(gf.Component())

    assert [p.name for p in swapped().ports] == ["o1", "o2"]


def test_ports_definition_with_a_wrong_count_raises() -> None:
    @gf.cell(ports={"left": ["o1"]})
    def extra() -> gf.Component:
        return _two_ports(gf.Component())

    with pytest.raises(ValueError, match="defines ports, but they do not match"):
        extra()


def test_honoured_arguments_do_not_warn() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.cell(
            check_ports=False,
            post_process=[],
            ports={"left": ["o1"], "right": ["o2"]},
        )
        def honoured() -> gf.Component:
            return gf.Component()

    assert [str(w.message) for w in caught] == []


def test_tags_none_is_no_tags() -> None:
    @gf.cell(tags=None)
    def untagged() -> gf.Component:
        return gf.Component()

    assert untagged.tags == ()
    assert untagged() is not None


def test_register_factory_false_builds() -> None:
    @gf.cell(register_factory=False)
    def unregistered(a: int = 1) -> gf.Component:
        c = gf.Component()
        c.add_polygon([(0, 0), (1, 0), (1, 1)], layer=(1, 0))
        return c

    assert unregistered() is not unregistered(a=2)


def test_vcell_is_cell_with_a_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.vcell(basename="renamed", tags=("t",))
        def virtual() -> gf.Component:
            return gf.Component()

        @gf.vcell
        def bare() -> gf.Component:
            return gf.Component()

    assert [str(w.message) for w in caught] == [
        "gdsfactory10 has no virtual cells; `vcell` is `cell`, use `@gf.cell`"
    ] * 2
    assert not hasattr(virtual, "is_gf_vcell")
    assert not hasattr(virtual, "is_gf_cell")
    assert virtual.cell_name.endswith(".renamed")
    assert virtual.tags == ("t",)
    assert bare() is not None


def test_schematic_cell_forwards_its_arguments() -> None:
    @gf.schematic_cell(basename="renamed_schematic")
    def drawn() -> gf.Component:
        return gf.Component()

    assert drawn.is_gf_schematic_cell
    assert drawn.cell_name.endswith(".renamed_schematic")


def test_cell_with_module_name_forwards_its_arguments() -> None:
    @gf.cell_with_module_name(tags=("t",))
    def qualified() -> gf.Component:
        return gf.Component()

    assert qualified.tags == ("t",)


def test_snap_ports_still_warns() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.cell(snap_ports=False)
        def unsnapped() -> gf.Component:
            return gf.Component()

    assert len(caught) == 1
    assert "snap_ports" in str(caught[0].message)
    assert "removed" in str(caught[0].message)


@pytest.mark.parametrize(
    "argument",
    [
        {"info": {"a": 1}},
        {"set_settings": False},
        {"lvs_equivalent_ports": [["o1", "o2"]]},
        {"schematic_function": lambda: None},
    ],
)
def test_removed_arguments_warn_and_are_dropped(argument: dict[str, object]) -> None:
    (name,) = argument
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.cell(**argument)
        def dropped(a: int = 1) -> gf.Component:
            return gf.Component()

    assert len(caught) == 1
    assert name in str(caught[0].message)
    c = dropped(a=3)
    assert dict(c.info) == {}
    assert dict(c.settings) == {"a": 3}


def test_off_grid_port_stays_exact_in_native_gds_metadata(
    tmp_path: pathlib.Path,
) -> None:
    # `snap_ports` is removed: the stored port keeps its exact centre, and the
    # GDS writer preserves it alongside the snapped foreign transform.
    gf.open_store(str(tmp_path / "store.gdsf"))

    @gf.cell
    def off_grid_port() -> gf.Component:
        c = gf.Component()
        c.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(1, 0))
        c.add_port(
            name="o1", center=(0.0004, 0.5), width=0.5, orientation=180, layer=(1, 0)
        )
        return c

    component = off_grid_port()
    assert component.ports["o1"].center == (0.0004, 0.5)
    gdspath = component.write_gds(tmp_path / "off_grid_port.gds")
    assert gf.import_gds(gdspath).ports["o1"].center == (0.0004, 0.5)


def test_zero_argument_call_keeps_canonical_settings_and_hits() -> None:
    @gf.cell
    def defaults(
        length: float = 10,
        count: int = 2,
        size: tuple[float, float] = (1, 2),
    ) -> gf.Component:
        c = gf.Component()
        c.add_polygon([(0, 0), (length, 0), (length, 1), (0, 1)], layer=(1, 0))
        return c

    first = defaults()
    second = defaults()
    explicit = defaults(length=10.0, count=2, size=(1, 2))
    assert first.key == second.key == explicit.key
    assert first.settings.model_dump() == {
        "length": 10.0,
        "count": 2,
        "size": (1.0, 2.0),
    }


def test_precomputed_parameter_types_still_validate() -> None:
    @gf.cell
    def sequence_param(values: tuple[float, ...] = (1, 2)) -> gf.Component:
        return gf.Component()

    with pytest.raises(TypeError, match="is a tuple parameter"):
        sequence_param(3)  # ty: ignore[invalid-argument-type]


def test_flat_settings_preserve_scalar_types() -> None:
    values = [None, False, 1, 1.0, "Å", -(2**63), 2**63 - 1]
    c = gf.Component()
    c._set_settings([("items", values)])
    items = c.settings.model_dump()["items"]
    assert items == tuple(values)
    assert tuple(map(type, items)) == tuple(map(type, values))


def test_mixed_settings_call_conversion_hooks_once_in_order() -> None:
    calls: list[str] = []

    class Index(float):
        def __index__(self) -> int:
            calls.append("index")
            return 234

    class Ratio(str):
        def __float__(self) -> float:
            calls.append("float")
            return 4.5

    c = gf.Component()
    c._set_settings([("items", [0.5, Index(11), Ratio("chip"), 3])])
    assert c.settings.model_dump()["items"] == (0.5, 234, 4.5, 3)
    assert calls == ["index", "float"]


def test_settings_use_the_iterator_of_a_list_subclass() -> None:
    class Reverse(list[int]):
        def __iter__(self) -> Iterator[int]:
            return reversed(self)

    c = gf.Component()
    c._set_settings([("items", Reverse([1, 2, 3]))])
    assert c.settings.model_dump()["items"] == (3, 2, 1)


def test_settings_keep_large_integer_conversion_and_reject_invalid_items() -> None:
    c = gf.Component()
    c._set_settings([("items", [2**63])])
    value = c.settings.model_dump()["items"][0]
    assert isinstance(value, float)
    assert value == 2**63
    for invalid in [10**330, {1: "not a string key"}]:
        with pytest.raises(TypeError):
            c._set_settings([("items", [1, invalid])])


def test_settings_reject_invalid_text_consistently() -> None:
    c = gf.Component()
    for value in ["\ud800", [1, "\ud800"], (1, "\ud800")]:
        with pytest.raises(TypeError):
            c._set_settings([("items", value)])


def test_incomplete_map_parameter_is_rejected() -> None:
    c = gf.Component()
    for value in [{"kind": "map"}, [{"kind": "map"}]]:
        with pytest.raises(TypeError):
            c._set_settings([("items", value)])


@pytest.mark.parametrize("kind", ["cell", "cross_section"])
def test_reference_key_ignores_field_order(kind: str) -> None:
    from gdsfactory import _gdsf

    ref = {"kind": kind, "definition": "pkg.line", "params": {"length": 5.0}}

    def key(value: object) -> int:
        return _gdsf.content_key("test.cell", 43, [("value", value)], [])

    assert key(ref) == key(dict(reversed(ref.items())))
    assert key(ref) != key({**ref, "params": {"length": 6.0}})


def test_keyword_overrides_keep_the_default_call_intact() -> None:
    @gf.cell
    def track(
        length: float = 10.0, count: int = 2, *, width: float = 0.5
    ) -> gf.Component:
        c = gf.Component()
        c.info["area"] = length * count * width
        return c

    changed = track(width=1, length=20)
    assert changed.key == track(20.0, 2, width=1.0).key
    assert changed.key != track().key
    assert track(count=2).key == track().key
    assert changed.info["area"] == 40.0
    assert track().info["area"] == 10.0
    assert changed.settings.model_dump() == {"length": 20.0, "count": 2, "width": 1.0}


def test_keyword_overrides_reject_invalid_names() -> None:
    @gf.cell
    def track(width: float = 0.5) -> gf.Component:
        return gf.Component()

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        track(wdith=1.0)  # ty: ignore[unknown-argument]

    @gf.cell
    def positional(width: float = 0.5, /) -> gf.Component:
        return gf.Component()

    with pytest.raises(TypeError, match="positional.only"):
        positional(width=1.0)  # ty: ignore[unknown-argument]
