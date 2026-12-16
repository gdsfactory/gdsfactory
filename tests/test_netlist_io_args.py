"""gdsfactory 9.51's `get_netlist`, `get_netlist_recursive` and `import_gds`
arguments, as gdsfactory10 takes them. Expected values come from gdsfactory 9.51."""

from __future__ import annotations

import os
import pathlib
import warnings
from collections.abc import Iterator

import gdsfactory as gf
import pytest
from gdsfactory._migration import GdsfDivergenceWarning
from gdsfactory.get_netlist import (
    CountedNamer,
    SmartNamer,
    function_namer,
    get_netlist,
    get_netlist_recursive,
)
from gdsfactory.read.import_gds import import_gds, import_gds_multiple_top_cells


@pytest.fixture(autouse=True)
def _divergence_is_an_error() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", GdsfDivergenceWarning)
        yield


def _chain(n: int = 2) -> gf.Component:
    """`n` connected straights with the first one's `o1` exported: the last
    `o2` dangles."""
    c = gf.Component()
    refs = [c << gf.components.straight(length=5) for _ in range(n)]
    for a, b in zip(refs, refs[1:]):
        b.connect("o1", a.ports["o2"])
    c.add_port("o1", port=refs[0].ports["o1"])
    return c


def _tee() -> gf.Component:
    """Two straights connected to the same port: a multi-connect."""
    c = gf.Component()
    s1 = c << gf.components.straight(length=5)
    s2 = c << gf.components.straight(length=5)
    s3 = c << gf.components.straight(length=6)
    s2.connect("o1", s1.ports["o2"])
    s3.connect("o1", s1.ports["o2"])
    return c


def test_a_dangling_port_warns_by_default_as_gdsfactory() -> None:
    with pytest.warns(UserWarning, match=r"Unconnected ports: \['.*,o2'\]"):
        netlist = get_netlist(_chain())
    assert {"instances", "nets", "placements", "ports"} <= set(netlist)


def test_on_dangling_port_error_and_ignore() -> None:
    with pytest.raises(ValueError, match="Unconnected ports"):
        get_netlist(_chain(), on_dangling_port="error")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        get_netlist(_chain(), on_dangling_port="ignore")


def test_a_shared_net_is_not_policed() -> None:
    # A port joined to several others is a legitimate shared net; LVS catches
    # shorts, so `on_multi_connect` is removed (gdsfactory 9.51 raises here).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        netlist = get_netlist(_tee(), on_dangling_port="ignore")
    assert len(netlist["nets"]) == 2  # gdsfactory 9.51: 2
    with pytest.warns(GdsfDivergenceWarning, match="on_multi_connect"):
        get_netlist(_tee(), on_multi_connect="error", on_dangling_port="ignore")


@pytest.mark.parametrize("namer", [SmartNamer, CountedNamer])
def test_instance_namer_names_as_gdsfactory(
    namer: type[SmartNamer] | type[CountedNamer],
) -> None:
    netlist = get_netlist(
        _chain(3), instance_namer=namer(function_namer), on_dangling_port="ignore"
    )
    names = sorted(netlist["instances"])
    assert names == ["straight", "straight2", "straight3"]  # gdsfactory 9.51
    assert set(netlist["placements"]) == set(names)
    for net in netlist["nets"]:
        for port in (net["p1"], net["p2"]):
            assert port.split(",")[0] in names


def test_component_namer_function_namer_gives_the_leaf() -> None:
    netlist = get_netlist(
        gf.components.mzi(), component_namer=function_namer, on_dangling_port="ignore"
    )
    components = {inst["component"] for inst in netlist["instances"].values()}
    assert components == {"bend_euler", "mmi1x2", "straight"}  # gdsfactory 9.51


def test_serialization_max_digits_rounds_settings() -> None:
    def lengths(length: float, **kwargs: object) -> list[float]:
        c = gf.Component()
        c << gf.components.straight(length=length)
        netlist = get_netlist(c, on_dangling_port="ignore", **kwargs)
        result = []
        for inst in netlist["instances"].values():
            settings = inst["settings"]
            assert isinstance(settings, dict)
            result.append(settings["length"])
        return result

    # A deliberate divergence: the default (None) keeps every digit; 9.51's
    # default of 3 digits gives [1.235].
    assert lengths(1.23456) == [1.23456]
    assert lengths(1.23456, serialization_max_digits=3) == [1.235]  # gdsfactory 9.51
    assert lengths(1.23456, serialization_max_digits=5) == [1.23456]  # gdsfactory 9.51
    # None still cleans float noise: 0.1 + 0.2 is 0.30000000000000004.
    assert lengths(0.1 + 0.2) == [0.3]
    assert lengths(1 + 2**-52) == [1]


def test_port_matcher_is_dropped_with_a_divergence_warning() -> None:
    with pytest.warns(GdsfDivergenceWarning, match="port_matcher"):
        get_netlist(_chain(), port_matcher=lambda a, b: True, on_dangling_port="ignore")


def test_an_abutted_pair_without_a_connect_has_no_net() -> None:
    """A deliberate divergence: connectivity is recorded at connect time,
    never inferred from coincident ports, so an abutted pair
    without a connect has no net in gdsfactory10; gdsfactory 9.51 matches one by
    position and reports `[('straight,o2', 'straight2,o1')]`."""
    c = gf.Component()
    a = c << gf.components.straight(length=5)
    b = c << gf.components.straight(length=5)
    b.move((5, 0))
    del a
    with pytest.warns(UserWarning, match="Unconnected ports"):
        netlist = get_netlist(c)
    assert list(netlist["nets"]) == []


def test_component_get_netlist_takes_the_checks() -> None:
    with pytest.raises(ValueError, match="Unconnected ports"):
        _chain().get_netlist(on_dangling_port="error")
    netlists = gf.components.mzi().get_netlist(
        recursive=True, on_dangling_port="ignore"
    )
    assert len(netlists) == 1  # gdsfactory 9.51: 1


def test_get_netlist_recursive_takes_the_netlist_namer() -> None:
    netlists = get_netlist_recursive(
        gf.components.mzi(),
        netlist_namer=lambda component: "top",
        on_dangling_port="ignore",
    )
    assert list(netlists) == ["top"]


def _two_top_cells(tmp_path: pathlib.Path) -> str:
    path = os.fspath(tmp_path / "two.gds")
    gf.write_gds(
        [gf.components.straight(length=10), gf.components.mzi(delta_length=10)], path
    )
    return path


def test_import_gds_with_several_top_cells_needs_a_cellname(
    tmp_path: pathlib.Path,
) -> None:
    path = _two_top_cells(tmp_path)
    with pytest.raises(ValueError, match="GDS file has multiple top cells"):
        import_gds(path)


def test_import_gds_multiple_top_cells_reads_only_top_cells(
    tmp_path: pathlib.Path,
) -> None:
    path = _two_top_cells(tmp_path)
    cells = import_gds_multiple_top_cells(path)
    assert len(cells) == 2
    assert any(name.startswith("mzi") for name in cells)
    assert any(name.startswith("straight") for name in cells)
    with pytest.raises(ValueError, match="Unknown cellnames requested"):
        import_gds_multiple_top_cells(path, cellnames=["nope"])


def test_import_gds_runs_post_process(tmp_path: pathlib.Path) -> None:
    path = _two_top_cells(tmp_path)
    top = sorted(import_gds_multiple_top_cells(path))[0]

    def mark(component: gf.Component) -> None:
        component.info["pp"] = 1

    assert import_gds(path, cellname=top, post_process=[mark]).info["pp"] == 1
    cells = import_gds_multiple_top_cells(path, post_process=[mark])
    assert all(cell.info["pp"] == 1 for cell in cells.values())


@pytest.mark.parametrize("name", ["rename_duplicated_cells", "skip_new_cells"])
def test_import_gds_drops_the_klayout_conflict_options(
    tmp_path: pathlib.Path, name: str
) -> None:
    path = _two_top_cells(tmp_path)
    top = sorted(import_gds_multiple_top_cells(path))[0]
    with pytest.warns(GdsfDivergenceWarning, match=name):
        import_gds(path, cellname=top, **{name: True})


def test_clean_value_json_none_digits_cleans_float_noise_only() -> None:
    import numpy as np
    from gdsfactory.serialization import clean_value_json

    cleaned = clean_value_json(
        {
            "noise": 2.0000000000000004,
            "exact": 1.23456,
            "tiny": 1e-15,
            "array": np.array([0.1 + 0.2]),
        },
        serialization_max_digits=None,
    )
    assert cleaned == {"noise": 2, "exact": 1.23456, "tiny": 1e-15, "array": [0.3]}
    # An int still rounds as gdsfactory's.
    assert clean_value_json(1.23456, serialization_max_digits=3) == 1.235
