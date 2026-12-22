"""Tests for the gdsfactory `@cell` arguments gdsfactory10 honours.

Expected values are gdsfactory 9.51's, from running the same cells there.
Runs under `just python-test`.
"""

import pathlib
import warnings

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


def test_settings_extract_nested_parameter_values() -> None:
    component = gf.Component()
    component._set_settings(
        [
            ("none", None),
            ("flag", True),
            ("count", 2),
            ("ratio", 1.5),
            ("name", "x"),
            ("items", [(0, 0), (1, 1)]),
            ("mapping", {"b": 2, "a": [1, 2]}),
            ("payload", b"\x01\x02"),
            (
                "ref",
                {
                    "kind": "cross_section",
                    "definition": "demo.xs",
                    "params": {"width": 0.5},
                },
            ),
        ]
    )
    assert component.settings.model_dump() == {
        "none": None,
        "flag": True,
        "count": 2,
        "ratio": 1.5,
        "name": "x",
        "items": ((0, 0), (1, 1)),
        "mapping": {"a": (1, 2), "b": 2},
        "payload": (1, 2),
        "ref": {
            "kind": "cross_section",
            "definition": "demo.xs",
            "params": {"width": 0.5},
        },
    }
    with pytest.raises(TypeError):
        component._set_settings([("mapping", {1: "x"})])
    with pytest.raises(TypeError):
        component._set_settings([("values", {1})])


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
    assert first.key == second.key
    assert first.settings.model_dump() == {
        "length": 10.0,
        "count": 2,
        "size": (1.0, 2.0),
    }


def test_zero_argument_fast_path_still_checks_parameter_kinds() -> None:
    @gf.cell
    def sequence_param(values: tuple[float, ...] = (1, 2)) -> gf.Component:
        return gf.Component()

    with pytest.raises(TypeError, match="is a tuple parameter"):
        sequence_param(3)


def test_fast_binding_matches_signature() -> None:
    @gf.cell
    def shape(
        width: float = 1.0, height: float = 2.0, *, count: int = 3
    ) -> gf.Component:
        c = gf.Component()
        c.add_rectangle((1, 0), 0, 0, width, height)
        return c

    first = shape(1.5, height=3, count=4)
    assert first.settings.model_dump() == {
        "width": 1.5,
        "height": 3.0,
        "count": 4,
    }
    assert shape(1.5, 3.0, count=4).key == first.key
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        shape(extra=1)
    with pytest.raises(TypeError, match="multiple values"):
        shape(1.5, 2.0, height=3.0)

    @gf.cell
    def required(count: int) -> gf.Component:
        return gf.Component()

    with pytest.raises(TypeError, match="missing a required argument"):
        required()


def test_zero_argument_fast_path_canonicalizes_and_hits() -> None:
    @gf.cell
    def canonical(
        length: float = 10,
        size: tuple[float, float] = (1.5, 2.5),
        layer: tuple[int, int] = (1, 0),
    ) -> gf.Component:
        c = gf.Component()
        c.info["length_type"] = type(length).__name__
        c.info["length"] = length
        c.info["size"] = repr(size)
        c.info["layer"] = repr(layer)
        c.add_rectangle(layer, 0, 0, size[0], size[1])
        return c

    first = canonical()
    assert first.info["length_type"] == "float"
    assert first.info["length"] == 10.0
    assert first.info["size"] == repr((1.5, 2.5))
    assert first.info["layer"] == repr((1, 0))
    assert first.settings.model_dump() == {
        "length": 10.0,
        "size": (1.5, 2.5),
        "layer": (1, 0),
    }
    assert canonical().key == first.key
    assert canonical(length=10.0, size=(1.5, 2.5), layer=(1, 0)).key == first.key
