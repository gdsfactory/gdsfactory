from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import jsondiff
import kfactory as kf
import pandas as pd
import pytest
from pytest_regressions.data_regression import DataRegressionFixture

import gdsfactory as gf
from gdsfactory.gpdk.layer_map import LAYER
from gdsfactory.read.import_gds import import_gds, import_gds_multiple_top_cells
from gdsfactory.serialization import clean_value_json


def test_import_gds_info() -> None:
    """Ensures Component from GDS + YAML loads same component settings."""
    c1 = gf.components.straight(length=1.234)
    gdspath = c1.write_gds()

    c2 = gf.import_gds(gdspath)
    d1 = c1.to_dict()
    d2 = c2.to_dict()
    d = jsondiff.diff(d1, d2)
    assert len(d) == 0, d


def test_import_gds_hierarchy() -> None:
    """Import a GDS with hierarchy."""
    c0 = gf.components.mzi(delta_length=11)
    gdspath = c0.write_gds()

    c = import_gds(gdspath)
    assert c.name == c0.name, c.name


def test_import_gds_renames_active_layout_conflict(tmp_path: Path) -> None:
    """Rename a top cell that conflicts after copying into the active layout."""
    gf.clear_cache()
    gdspath = tmp_path / "shared_name.gds"
    source = gf.Component("shared_name")
    source.add_polygon([(0, 0), (1, 0), (1, 1)], layer=(1, 0))
    source.write_gds(gdspath)

    gf.clear_cache()
    existing = gf.Component("shared_name")
    original_debug_names = kf.config.debug_names
    try:
        kf.config.debug_names = True
        imported = import_gds(gdspath, rename_duplicated_cells=True)
    finally:
        kf.config.debug_names = original_debug_names

    assert existing.name == "shared_name"
    assert imported.name == "shared_name$1"
    assert not imported.bbox().empty()


def test_import_gds_renames_active_layout_subcell_conflict(tmp_path: Path) -> None:
    """Rename a conflicting child without modifying the active-layout cell."""
    gf.clear_cache()
    gdspath = tmp_path / "hierarchy.gds"
    source_child = gf.Component("shared_child")
    source_child.add_polygon([(0, 0), (2, 0), (2, 2)], layer=(1, 0))
    source_top = gf.Component("source_top")
    source_top.add_ref(source_child, name="child")
    source_top.write_gds(gdspath)

    gf.clear_cache()
    existing_child = gf.Component("shared_child")
    existing_child.add_polygon([(0, 0), (10, 0), (10, 10)], layer=(2, 0))
    original_debug_names = kf.config.debug_names
    try:
        kf.config.debug_names = True
        imported = import_gds(gdspath, rename_duplicated_cells=True)
    finally:
        kf.config.debug_names = original_debug_names

    imported_child = imported.insts["child"].cell
    assert imported.name == "source_top"
    assert existing_child.name == "shared_child"
    assert existing_child.bbox() == kf.kdb.DBox(0, 0, 10, 10)
    assert imported_child.name == "shared_child$1"
    assert imported_child.bbox() == kf.kdb.DBox(0, 0, 2, 2)


@pytest.mark.parametrize("reader", [import_gds, import_gds_multiple_top_cells])
def test_import_gds_cleans_up_temp_kcl_on_read_error(
    tmp_path: Path, reader: Callable[..., object]
) -> None:
    gdspath = tmp_path / "missing.gds"

    with pytest.raises(RuntimeError):
        reader(gdspath)

    assert str(gdspath) not in kf.layout.kcls


@pytest.mark.parametrize("reader", [import_gds, import_gds_multiple_top_cells])
def test_import_gds_cleans_up_temp_kcl_on_post_process_error(
    tmp_path: Path, reader: Callable[..., object]
) -> None:
    gdspath = gf.components.straight().write_gds(tmp_path / "straight.gds")

    def fail_post_process(component: gf.Component) -> None:
        raise RuntimeError("post process failed")

    with pytest.raises(RuntimeError, match="post process failed"):
        reader(gdspath, post_process=(fail_post_process,))

    assert str(gdspath) not in kf.layout.kcls


def _cell_names() -> list[str]:
    return [c.name for c in gf.kcl.layout.each_cell()]


@pytest.mark.parametrize("reader", [import_gds, import_gds_multiple_top_cells])
def test_import_gds_post_process_error_leaves_no_cells_in_kcl(
    tmp_path: Path, reader: Callable[..., object]
) -> None:
    """A failing post-process must not leave the copied cells in gf.kcl."""
    existing = gf.components.straight()
    gdspath = existing.write_gds(tmp_path / "straight.gds")

    names_before = _cell_names()
    indices_before = {c.cell_index() for c in gf.kcl.layout.each_cell()}
    copied_counts: list[int] = []

    def fail_post_process(component: gf.Component) -> None:
        # the copy already happened, so the name clash exists at this point
        copied_counts.append(len(_cell_names()))
        raise RuntimeError("post process failed")

    with pytest.raises(RuntimeError, match="post process failed"):
        reader(gdspath, post_process=(fail_post_process,))

    assert copied_counts
    assert copied_counts[0] > len(names_before)
    names_after = _cell_names()
    assert len(names_after) == len(names_before)
    assert set(names_after) == set(names_before)
    assert {c.cell_index() for c in gf.kcl.layout.each_cell()} == indices_before


@pytest.mark.parametrize("reader", [import_gds, import_gds_multiple_top_cells])
def test_import_gds_post_process_error_leaves_no_duplicate_names(
    tmp_path: Path, reader: Callable[..., object]
) -> None:
    existing = gf.components.straight()
    gdspath = existing.write_gds(tmp_path / "straight.gds")

    def fail_post_process(component: gf.Component) -> None:
        raise RuntimeError("post process failed")

    # other tests may already have left a cell with this name: compare counts
    count_before = _cell_names().count(existing.name)

    with pytest.raises(RuntimeError, match="post process failed"):
        reader(gdspath, post_process=(fail_post_process,))

    assert _cell_names().count(existing.name) == count_before


@pytest.mark.parametrize("reader", [import_gds, import_gds_multiple_top_cells])
def test_import_gds_post_process_error_keeps_existing_cell_unchanged(
    tmp_path: Path, reader: Callable[..., object]
) -> None:
    existing = gf.components.straight()
    gdspath = existing.write_gds(tmp_path / "straight.gds")

    name = existing.name
    cell_index = existing.cell_index()
    bbox = existing.dbbox()
    n_polygons = {
        layer: len(polygons) for layer, polygons in existing.get_polygons().items()
    }
    port_names = [p.name for p in existing.ports]
    lookup_before = gf.kcl.layout.cell(name)

    def fail_post_process(component: gf.Component) -> None:
        raise RuntimeError("post process failed")

    with pytest.raises(RuntimeError, match="post process failed"):
        reader(gdspath, post_process=(fail_post_process,))

    assert not existing.kdb_cell._destroyed()
    assert existing.name == name
    assert existing.cell_index() == cell_index
    # the name lookup still resolves to the cell it resolved to before
    assert gf.kcl.layout.cell(name) == lookup_before
    assert existing.dbbox() == bbox
    assert {
        layer: len(polygons) for layer, polygons in existing.get_polygons().items()
    } == n_polygons
    assert [p.name for p in existing.ports] == port_names
    # the cached factory still returns the very same cell
    assert gf.components.straight().cell_index() == cell_index


def test_import_gds_multiple_top_cells_cleans_up_temp_kcl_on_cellname_error(
    tmp_path: Path,
) -> None:
    gdspath = gf.components.straight().write_gds(tmp_path / "straight.gds")

    with pytest.raises(ValueError, match="Unknown cellnames requested"):
        import_gds_multiple_top_cells(gdspath, cellnames=["missing"])

    assert str(gdspath) not in kf.layout.kcls


def test_import_json_label(data_regression: DataRegressionFixture) -> None:
    """Import ports from GDS."""
    c = gf.components.straight().dup()
    c.name = "straight__test_import_json_label"
    c1 = gf.labels.add_label_json(c)
    gdspath = c1.write_gds()
    csvpath = gf.labels.write_labels(gdspath, prefixes=["{"])

    df = pd.read_csv(csvpath)
    settings = json.loads(df.iloc[0].text)
    if data_regression:
        settings = clean_value_json(settings)
        data_regression.check(settings)


def test_import_gds_array() -> None:
    """Import a GDS with InstanceArray."""
    c0 = gf.components.array(
        gf.components.compass(layer="WG"),
        rows=2,
        columns=2,
        column_pitch=10,
        row_pitch=10,
    )
    gdspath = c0.write_gds()

    c1 = import_gds(gdspath)
    assert len(c1.get_polygons()[LAYER.WG]) == 4, len(c1.get_polygons()[LAYER.WG])


def test_import_gds_ports(data_regression: DataRegressionFixture) -> None:
    """Import the ports."""
    c0 = gf.components.straight()
    gdspath = c0.write_gds()

    c1 = import_gds(
        gdspath,
    )
    assert len(c1.ports) == 2, f"{len(c1.ports)}"
    if data_regression:
        data_regression.check(c1.to_dict())


def test_import_gds_subcell(data_regression: DataRegressionFixture) -> None:
    c0 = gf.Component()
    c1 = gf.components.mzi()
    c0.add_ref(c1, name="mzi")

    gdspath = c0.write_gds()

    l0 = gf.import_gds(gdspath)
    l1 = l0.insts["mzi"].cell

    assert len(l1.ports) == 2
    assert l1.settings == c1.settings


def test_import_gds_cross_section_naming_conflict(tmp_path: Path) -> None:
    """Import a GDS whose port cross-section matches an existing one under a different name.

    Ports are serialized by cross-section name, so an older GDS may reference a
    structurally-identical cross-section under a legacy name. A second explicit
    name must raise instead of inserting an alias into kfactory's registry.
    """
    gf.gpdk.PDK.activate()

    width_dbu = 602  # even (dbu symmetry) and unlikely to collide with defaults
    layer_info = kf.kdb.LayerInfo(2, 0)
    legacy_name = "strip_legacy_conflict"
    canonical_name = "strip_canonical_conflict"

    # Build an isolated layout whose top cell has a port using ``legacy_name``,
    # then write it to a GDS. Using a separate KCLayout keeps the file's name out
    # of the global registry so the conflict only arises at import time.
    file_kcl = kf.KCLayout("legacy_file_layout_conflict")
    enclosure = file_kcl.get_enclosure(
        kf.LayerEnclosure(sections=[], main_layer=layer_info)
    )
    xs_legacy = file_kcl.get_symmetrical_cross_section(
        kf.SymmetricalCrossSection(
            width=width_dbu, enclosure=enclosure, name=legacy_name
        )
    )
    cell = file_kcl.kcell("TOP_LEGACY_CONFLICT")
    cell.shapes(file_kcl.layout.layer(layer_info)).insert(
        kf.kdb.Box(0, -width_dbu // 2, 10000, width_dbu // 2)
    )
    cell.create_port(
        name="o1",
        trans=kf.kdb.Trans(0, False, 0, 0),
        cross_section=xs_legacy,
        port_type="optical",
    )
    cell.set_meta_data()
    gdspath = tmp_path / "legacy.gds"
    file_kcl.write(str(gdspath))

    registry = kf.kcl.cross_sections.cross_sections
    keys_before = set(registry)
    try:
        # Register the same structure globally under a different (canonical) name.
        kf.kcl.get_symmetrical_cross_section(
            kf.SymmetricalCrossSection(
                width=width_dbu,
                enclosure=kf.kcl.get_enclosure(
                    kf.LayerEnclosure(sections=[], main_layer=layer_info)
                ),
                name=canonical_name,
            )
        )

        with pytest.raises(kf.exceptions.CrossSectionNamingConflictError):
            import_gds(gdspath)
        assert legacy_name not in registry
    finally:
        for key in set(registry) - keys_before:
            del registry[key]
        file_kcl.library.delete()
        kf.layout.kcls.pop(file_kcl.name, None)


def test_import_gds_cross_section_radius_conflict(tmp_path: Path) -> None:
    """A genuine radius conflict must still surface instead of being silently aliased."""
    gf.gpdk.PDK.activate()

    width_dbu = 604
    layer_info = kf.kdb.LayerInfo(3, 0)

    file_kcl = kf.KCLayout("legacy_file_layout_radius")
    enclosure = file_kcl.get_enclosure(
        kf.LayerEnclosure(sections=[], main_layer=layer_info)
    )
    xs_legacy = file_kcl.get_symmetrical_cross_section(
        kf.SymmetricalCrossSection(
            width=width_dbu,
            enclosure=enclosure,
            name="strip_radius_legacy",
            radius=5000,
        )
    )
    cell = file_kcl.kcell("TOP_RADIUS")
    cell.shapes(file_kcl.layout.layer(layer_info)).insert(
        kf.kdb.Box(0, -width_dbu // 2, 10000, width_dbu // 2)
    )
    cell.create_port(
        name="o1",
        trans=kf.kdb.Trans(0, False, 0, 0),
        cross_section=xs_legacy,
        port_type="optical",
    )
    cell.set_meta_data()
    gdspath = tmp_path / "legacy_radius.gds"
    file_kcl.write(str(gdspath))

    registry = kf.kcl.cross_sections.cross_sections
    keys_before = set(registry)
    try:
        # Same structure, but a different (incompatible) radius: must not be aliased.
        kf.kcl.get_symmetrical_cross_section(
            kf.SymmetricalCrossSection(
                width=width_dbu,
                enclosure=kf.kcl.get_enclosure(
                    kf.LayerEnclosure(sections=[], main_layer=layer_info)
                ),
                name="strip_radius_canonical",
                radius=10000,
            )
        )
        with pytest.raises(kf.exceptions.CrossSectionNamingConflictError):
            import_gds(gdspath)
    finally:
        for key in set(registry) - keys_before:
            del registry[key]
        file_kcl.library.delete()
        kf.layout.kcls.pop(file_kcl.name, None)


def import_same_file_twice() -> None:
    c1 = gf.c.straight()
    gdspath = c1.write_gds()

    c2 = gf.import_gds(gdspath)
    c3 = gf.import_gds(gdspath)

    c = gf.Component()
    c.add_ref(c2)
    c.add_ref(c3)
    c.write_gds()
    assert c
