"""GDS regression test. Inspired by lytest."""

from __future__ import annotations

import filecmp
import pathlib
import shutil
from dataclasses import dataclass, field
from typing import Literal

import kfactory as kf
from kfactory import DKCell, KCLayout, kdb, logger

import gdsfactory as gf
from gdsfactory.config import CONF, PATH
from gdsfactory.name import clean_name, get_name_short


@dataclass
class LayerDiff:
    layer: tuple[int, int]
    xor_area: float
    ref_area: float
    run_area: float
    iou: float
    bbox: tuple[float, float, float, float] | None
    polygon_count_ref: int
    polygon_count_run: int
    present_in: str


@dataclass
class DiffResult:
    has_differences: bool
    layers: list[LayerDiff] = field(default_factory=list)

    def __bool__(self) -> bool:
        """Return True if differences were found."""
        return self.has_differences


class GeometryDifference(Exception):
    pass


PathType = pathlib.Path | str


def xor(
    old: KCLayout,
    new: KCLayout,
    test_name: str = "",
    ignore_sliver_differences: bool | None = None,
    ignore_cell_name_differences: bool | None = None,
    ignore_label_differences: bool | None = None,
    stagger: bool = True,
    sliver_tolerance: int = 1,
) -> DKCell:
    """Returns XOR of two layouts.

    Args:
        old: reference layout.
        new: run layout.
        test_name: prefix for the new cell.
        ignore_sliver_differences: if True, ignores any sliver differences in the XOR result. If None (default), defers to the value set in CONF.difftest_ignore_sliver_differences
        ignore_cell_name_differences: if True, ignores any cell name differences. If None (default), defers to the value set in CONF.difftest_ignore_cell_name_differences
        ignore_label_differences: if True, ignores any label differences when run in XOR mode. If None (default) defers to the value set in CONF.difftest_ignore_label_differences
        stagger: if True, staggers the old/new/xor views. If False, all three are overlaid.
        sliver_tolerance: tolerance in database units for sliver detection. Default is 1.
    """
    if ignore_sliver_differences is None:
        ignore_sliver_differences = CONF.difftest_ignore_sliver_differences

    if ignore_cell_name_differences is None:
        ignore_cell_name_differences = CONF.difftest_ignore_cell_name_differences

    if ignore_label_differences is None:
        ignore_label_differences = CONF.difftest_ignore_label_differences

    if old.kcl.dbu != new.kcl.dbu:
        raise ValueError(
            f"dbu is different in old {old.kcl.dbu} and new {new.kcl.dbu} cells"
        )

    if sliver_tolerance < 0:
        raise ValueError(f"{sliver_tolerance=} must be positive")

    equivalent = True
    ld = kdb.LayoutDiff()

    a_regions: dict[int, kdb.Region] = {}
    a_texts: dict[int, kdb.Texts] = {}
    b_regions: dict[int, kdb.Region] = {}
    b_texts: dict[int, kdb.Texts] = {}

    def get_region(key: int, regions: dict[int, kdb.Region]) -> kdb.Region:
        if key not in regions:
            reg = kdb.Region()
            regions[key] = reg
            return reg
        return regions[key]

    def get_texts(key: int, texts_dict: dict[int, kdb.Texts]) -> kdb.Texts:
        if key not in texts_dict:
            texts = kdb.Texts()
            texts_dict[key] = texts
            return texts
        return texts_dict[key]

    def polygon_diff_a(anotb: kdb.Polygon, prop_id: int) -> None:
        get_region(ld.layer_index_a(), a_regions).insert(anotb)

    def polygon_diff_b(bnota: kdb.Polygon, prop_id: int) -> None:
        get_region(ld.layer_index_b(), b_regions).insert(bnota)

    def cell_diff_a(cell: kdb.Cell) -> None:
        nonlocal equivalent
        print(f"{cell.name} only in old")
        if not ignore_cell_name_differences:
            equivalent = False

    def cell_diff_b(cell: kdb.Cell) -> None:
        nonlocal equivalent
        print(f"{cell.name} only in new")
        if not ignore_cell_name_differences:
            equivalent = False

    def text_diff_a(anotb: kdb.Text, prop_id: int) -> None:
        print("Text only in old")
        get_texts(ld.layer_index_a(), a_texts).insert(anotb)

    def text_diff_b(bnota: kdb.Text, prop_id: int) -> None:
        print("Text only in new")
        get_texts(ld.layer_index_b(), b_texts).insert(bnota)

    ld.on_cell_in_a_only = lambda anotb: cell_diff_a(anotb)  # type: ignore[assignment]
    ld.on_cell_in_b_only = lambda anotb: cell_diff_b(anotb)  # type: ignore[assignment]
    ld.on_text_in_a_only = lambda anotb, prop_id: text_diff_a(anotb, prop_id)  # type: ignore[assignment]
    ld.on_text_in_b_only = lambda anotb, prop_id: text_diff_b(anotb, prop_id)  # type: ignore[assignment]

    ld.on_polygon_in_a_only = lambda anotb, prop_id: polygon_diff_a(anotb, prop_id)  # type: ignore[assignment]
    ld.on_polygon_in_b_only = lambda anotb, prop_id: polygon_diff_b(anotb, prop_id)  # type: ignore[assignment]

    if ignore_cell_name_differences:
        ld.on_cell_name_differs = lambda anotb: print(f"cell name differs {anotb.name}")  # type: ignore[assignment]
        equal = ld.compare(
            old.kdb_cell,
            new.kdb_cell,
            kdb.LayoutDiff.SmartCellMapping | kdb.LayoutDiff.Verbose,
            1,
        )
    else:
        equal = ld.compare(old.kdb_cell, new.kdb_cell, kdb.LayoutDiff.Verbose, 1)

    if not ignore_label_differences and (a_texts or b_texts):
        equivalent = False
    if equal:
        return gf.Component(name="xor_empty")
    c = DKCell(name=f"{test_name}_difftest")
    ref = old
    run = new

    old_kcell = DKCell(name=f"{test_name}_old")
    new_kcell = DKCell(name=f"{test_name}_new")

    old_kcell.copy_tree(ref.kdb_cell)
    new_kcell.copy_tree(run.kdb_cell)

    old_kcell.name = f"{test_name}_old"
    new_kcell.name = f"{test_name}_new"

    old_ref = c << old_kcell
    new_ref = c << new_kcell

    dy = 10
    if stagger:
        old_ref.movey(+old_kcell.ysize + dy)
        new_ref.movey(-old_kcell.ysize - dy)

    layer_label = kf.kcl.layout.layer(1, 0)
    c.shapes(layer_label).insert(kf.kdb.DText("old", old_ref.dtrans))
    c.shapes(layer_label).insert(kf.kdb.DText("new", new_ref.dtrans))
    c.shapes(layer_label).insert(
        kf.kdb.DText(
            "xor", kf.kdb.DTrans(new_ref.xmin, old_ref.ymax - old_ref.ysize - dy)
        )
    )

    print("Running XOR on differences...")
    # assume equivalence until we find XOR differences, determined significant by the settings
    diff = DKCell(name=f"{test_name}_xor")

    for layer in c.kcl.layer_infos():
        # exists in both
        if (
            new_kcell.kcl.layout.find_layer(layer) is not None
            and old_kcell.kcl.layout.find_layer(layer) is not None
        ):
            layer_ref = old_kcell.layer(layer)
            layer_run = new_kcell.layer(layer)

            region_run = kdb.Region(new_kcell.begin_shapes_rec(layer_run))
            region_ref = kdb.Region(old_kcell.begin_shapes_rec(layer_ref))
            region_diff = region_run ^ region_ref

            if not region_diff.is_empty():
                layer_id = c.layer(layer)
                region_xor = region_ref ^ region_run
                diff.shapes(layer_id).insert(region_xor)
                xor_w_tolerance = region_xor.sized(-sliver_tolerance)
                is_sliver = xor_w_tolerance.is_empty()
                message = f"{test_name}: XOR difference on layer {layer}"
                if is_sliver:
                    message += " (sliver)"
                    if not ignore_sliver_differences:
                        equivalent = False
                else:
                    equivalent = False
                print(message)
        # only in new
        elif new_kcell.kcl.layout.find_layer(layer) is not None:
            layer_id = new_kcell.layer(layer)
            region = kdb.Region(new_kcell.begin_shapes_rec(layer_id))
            diff.shapes(c.kcl.layer(layer)).insert(region)
            print(f"{test_name}: layer {layer} only exists in updated cell")
            equivalent = False

        # only in old
        elif old_kcell.kcl.layout.find_layer(layer) is not None:
            layer_id = old_kcell.layer(layer)
            region = kdb.Region(old_kcell.begin_shapes_rec(layer_id))
            diff.shapes(c.kcl.layer(layer)).insert(region)
            print(f"{test_name}: layer {layer} missing from updated cell")
            equivalent = False

        _ = c << diff
    return c


def diff(
    ref_file: PathType,
    run_file: PathType,
    xor: bool = True,
    test_name: str = "",
    ignore_sliver_differences: bool | None = None,
    ignore_cell_name_differences: bool | None = None,
    ignore_label_differences: bool | None = None,
    show: bool = False,
    stagger: bool = True,
    out_file: PathType | None = None,
    sliver_tolerance: int = 1,
) -> DiffResult:
    """Returns DiffResult with per-layer metrics. Truthy when files differ (backward compatible).

    Args:
        ref_file: reference (old) file.
        run_file: run (new) file.
        xor: runs xor on every layer between old and run files.
        test_name: prefix for the new cell.
        ignore_sliver_differences: if True, ignores any sliver differences in the XOR result. If None (default), defers to the value set in CONF.difftest_ignore_sliver_differences
        ignore_cell_name_differences: if True, ignores any cell name differences. If None (default), defers to the value set in CONF.difftest_ignore_cell_name_differences
        ignore_label_differences: if True, ignores any label differences when run in XOR mode. If None (default) defers to the value set in CONF.difftest_ignore_label_differences
        show: shows diff in klayout.
        stagger: if True, staggers the old/new/xor views. If False, all three are overlaid.
        out_file: if not None, saves the diff to the specified file.
        sliver_tolerance: tolerance in database units for sliver detection. Default is 1.
    """
    ref_file, run_file = pathlib.Path(ref_file), pathlib.Path(run_file)
    if ref_file == run_file:
        return DiffResult(has_differences=False)

    old = read_top_cell(ref_file)
    new = read_top_cell(run_file)

    if ignore_sliver_differences is None:
        ignore_sliver_differences = CONF.difftest_ignore_sliver_differences

    if ignore_cell_name_differences is None:
        ignore_cell_name_differences = CONF.difftest_ignore_cell_name_differences

    if ignore_label_differences is None:
        ignore_label_differences = CONF.difftest_ignore_label_differences

    if old.kcl.dbu != new.kcl.dbu:
        raise ValueError(
            f"dbu is different in old {old.kcl.dbu} {ref_file} and new {new.kcl.dbu} {run_file} files"
        )

    if sliver_tolerance < 0:
        raise ValueError(f"{sliver_tolerance=} must be positive")

    dbu = old.kcl.dbu
    dbu2 = dbu * dbu
    layer_diffs: list[LayerDiff] = []
    equivalent = True
    ld = kdb.LayoutDiff()

    a_regions: dict[int, kdb.Region] = {}
    a_texts: dict[int, kdb.Texts] = {}
    b_regions: dict[int, kdb.Region] = {}
    b_texts: dict[int, kdb.Texts] = {}

    def get_region(key: int, regions: dict[int, kdb.Region]) -> kdb.Region:
        if key not in regions:
            reg = kdb.Region()
            regions[key] = reg
            return reg
        return regions[key]

    def get_texts(key: int, texts_dict: dict[int, kdb.Texts]) -> kdb.Texts:
        if key not in texts_dict:
            texts = kdb.Texts()
            texts_dict[key] = texts
            return texts
        return texts_dict[key]

    def polygon_diff_a(anotb: kdb.Polygon, prop_id: int) -> None:
        get_region(ld.layer_index_a(), a_regions).insert(anotb)

    def polygon_diff_b(bnota: kdb.Polygon, prop_id: int) -> None:
        get_region(ld.layer_index_b(), b_regions).insert(bnota)

    def cell_diff_a(cell: kdb.Cell) -> None:
        nonlocal equivalent
        print(f"{cell.name} only in old")
        if not ignore_cell_name_differences:
            equivalent = False

    def cell_diff_b(cell: kdb.Cell) -> None:
        nonlocal equivalent
        print(f"{cell.name} only in new")
        if not ignore_cell_name_differences:
            equivalent = False

    def text_diff_a(anotb: kdb.Text, prop_id: int) -> None:
        print("Text only in old")
        get_texts(ld.layer_index_a(), a_texts).insert(anotb)

    def text_diff_b(bnota: kdb.Text, prop_id: int) -> None:
        print("Text only in new")
        get_texts(ld.layer_index_b(), b_texts).insert(bnota)

    ld.on_cell_in_a_only = cell_diff_a  # type: ignore[assignment]
    ld.on_cell_in_b_only = cell_diff_b  # type: ignore[assignment]
    ld.on_text_in_a_only = text_diff_a  # type: ignore[assignment]
    ld.on_text_in_b_only = text_diff_b  # type: ignore[assignment]

    ld.on_polygon_in_a_only = polygon_diff_a  # type: ignore[assignment]
    ld.on_polygon_in_b_only = polygon_diff_b  # type: ignore[assignment]

    if ignore_cell_name_differences:
        ld.on_cell_name_differs = lambda anotb: print(f"cell name differs {anotb.name}")  # type: ignore[assignment]
        equal = ld.compare(
            old.kdb_cell,
            new.kdb_cell,
            kdb.LayoutDiff.SmartCellMapping | kdb.LayoutDiff.Verbose,
            1,
        )
    else:
        equal = ld.compare(old.kdb_cell, new.kdb_cell, kdb.LayoutDiff.Verbose, 1)

    if not ignore_label_differences and (a_texts or b_texts):
        equivalent = False

    if not equal:
        ref = old
        run = new
        comparison_kcl = ref.kcl
        c = DKCell(name=f"{test_name}_difftest", kcl=comparison_kcl)

        old = DKCell(name=f"{test_name}_old", kcl=comparison_kcl)
        new = DKCell(name=f"{test_name}_new", kcl=comparison_kcl)

        old.copy_tree(ref.kdb_cell)
        new.copy_tree(run.kdb_cell)

        old.name = f"{test_name}_old"
        new.name = f"{test_name}_new"

        old_ref = c << old
        new_ref = c << new

        dy = 10
        if stagger:
            old_ref.movey(+old.ysize + dy)
            new_ref.movey(-old.ysize - dy)

        layer_label = comparison_kcl.layout.layer(1, 0)
        c.shapes(layer_label).insert(kf.kdb.DText("old", old_ref.dtrans))
        c.shapes(layer_label).insert(kf.kdb.DText("new", new_ref.dtrans))
        if xor:
            c.shapes(layer_label).insert(
                kf.kdb.DText(
                    "xor",
                    kf.kdb.DTrans(new_ref.xmin, old_ref.ymax - old_ref.ysize - dy),
                )
            )

        if xor:
            print("Running XOR on differences...")
            # assume equivalence until we find XOR differences, determined significant by the settings
            diff = DKCell(name=f"{test_name}_xor", kcl=comparison_kcl)

            for layer in c.kcl.layer_infos():
                # exists in both
                if (
                    new.kcl.layout.find_layer(layer) is not None
                    and old.kcl.layout.find_layer(layer) is not None
                ):
                    layer_ref = old.layer(layer)
                    layer_run = new.layer(layer)

                    region_run = kdb.Region(new.begin_shapes_rec(layer_run))
                    region_ref = kdb.Region(old.begin_shapes_rec(layer_ref))
                    region_diff = region_run ^ region_ref

                    if not region_diff.is_empty():
                        layer_id = c.layer(layer)
                        region_xor = region_ref ^ region_run
                        diff.shapes(layer_id).insert(region_xor)
                        xor_w_tolerance = region_xor.sized(-sliver_tolerance)
                        is_sliver = xor_w_tolerance.is_empty()
                        message = f"{test_name}: XOR difference on layer {layer}"
                        if is_sliver:
                            message += " (sliver)"
                            if not ignore_sliver_differences:
                                equivalent = False
                        else:
                            equivalent = False
                        print(message)

                        ref_area = region_ref.area() * dbu2
                        run_area = region_run.area() * dbu2
                        xor_area = region_xor.area() * dbu2
                        intersection = (ref_area + run_area - xor_area) / 2
                        union = ref_area + run_area - intersection
                        iou = intersection / union if union > 0 else 1.0
                        xor_bbox = region_xor.bbox()
                        ref_empty = region_ref.is_empty()
                        run_empty = region_run.is_empty()
                        present_in: Literal["both", "ref_only", "run_only"]
                        if ref_empty:
                            present_in = "run_only"
                        elif run_empty:
                            present_in = "ref_only"
                        else:
                            present_in = "both"
                        layer_diffs.append(
                            LayerDiff(
                                layer=(layer.layer, layer.datatype),
                                xor_area=xor_area,
                                ref_area=ref_area,
                                run_area=run_area,
                                iou=iou,
                                bbox=(
                                    xor_bbox.left * dbu,
                                    xor_bbox.bottom * dbu,
                                    xor_bbox.right * dbu,
                                    xor_bbox.top * dbu,
                                ),
                                polygon_count_ref=region_ref.count(),
                                polygon_count_run=region_run.count(),
                                present_in=present_in,
                            )
                        )
                # only in new
                elif new.kcl.layout.find_layer(layer) is not None:
                    layer_id = new.layer(layer)
                    region = kdb.Region(new.begin_shapes_rec(layer_id))
                    diff.shapes(c.kcl.layer(layer)).insert(region)
                    print(f"{test_name}: layer {layer} only exists in updated cell")
                    equivalent = False
                    run_area = region.area() * dbu2
                    bbox = region.bbox()
                    layer_diffs.append(
                        LayerDiff(
                            layer=(layer.layer, layer.datatype),
                            xor_area=run_area,
                            ref_area=0.0,
                            run_area=run_area,
                            iou=0.0,
                            bbox=(
                                bbox.left * dbu,
                                bbox.bottom * dbu,
                                bbox.right * dbu,
                                bbox.top * dbu,
                            ),
                            polygon_count_ref=0,
                            polygon_count_run=region.count(),
                            present_in="run_only",
                        )
                    )

                # only in old
                elif old.kcl.layout.find_layer(layer) is not None:
                    layer_id = old.layer(layer)
                    region = kdb.Region(old.begin_shapes_rec(layer_id))
                    diff.shapes(c.kcl.layer(layer)).insert(region)
                    print(f"{test_name}: layer {layer} missing from updated cell")
                    equivalent = False
                    ref_area = region.area() * dbu2
                    bbox = region.bbox()
                    layer_diffs.append(
                        LayerDiff(
                            layer=(layer.layer, layer.datatype),
                            xor_area=ref_area,
                            ref_area=ref_area,
                            run_area=0.0,
                            iou=0.0,
                            bbox=(
                                bbox.left * dbu,
                                bbox.bottom * dbu,
                                bbox.right * dbu,
                                bbox.top * dbu,
                            ),
                            polygon_count_ref=region.count(),
                            polygon_count_run=0,
                            present_in="ref_only",
                        )
                    )

            _ = c << diff
            if equivalent:
                print("No significant XOR differences between layouts!")
        else:
            # if no additional xor verification, the two files are not equivalent
            equivalent = False

        if not equivalent:
            if out_file is not None:
                c.write(out_file)
            if show:
                # The diff cell holds copies of both layouts, so it needs no
                # libraries. Writing them would also write the active layout,
                # which fails if it holds cells with the same name.
                c.show(use_libraries=False)

        return DiffResult(has_differences=not equivalent, layers=layer_diffs)
    return DiffResult(has_differences=False)


def difftest(
    component: gf.Component,
    test_name: str | None = None,
    dirpath: pathlib.Path = PATH.gds_ref,
    xor: bool = True,
    dirpath_run: pathlib.Path = PATH.gds_run,
    ignore_sliver_differences: bool | None = None,
    sliver_tolerance: int = 1,
    file_format: Literal["gds", "oas"] = "gds",
) -> None:
    """Avoids GDS regressions tests on the GeometryDifference.

    If files are the same it returns None. If files are different runs XOR
    between new component and the GDS reference stored in dirpath and
    raises GeometryDifference if there are differences and show differences in KLayout.

    If it runs for the fist time it just stores the GDS reference.

    Args:
        component: to test if it has changed.
        test_name: used to store the GDS file.
        dirpath: directory where reference files are stored.
        xor: runs XOR.
        dirpath_run: directory to store gds file generated by the test.
        ignore_sliver_differences: if True, ignores any sliver differences in the XOR result.
            If None (default), defers to the value set in CONF.difftest_ignore_sliver_differences
        sliver_tolerance: tolerance in database units for sliver detection. Default is 1.
        file_format: "gds" (GDSII) or "oas" (OASIS) for the reference and run files.
            OASIS references are several times smaller and also smaller in git
            history. They are written without CBLOCK compression, because
            deflate-compressed blocks prevent git from delta-compressing
            successive versions of a reference.
    """
    test_name = test_name or (
        f"{component.function_name}_{component.name}"
        if hasattr(component, "function_name")
        and component.name != component.function_name
        else f"{component.name}"
    )
    filename = f"{test_name}.gds"
    dirpath_ref = dirpath
    dirpath_ref.mkdir(exist_ok=True, parents=True)
    dirpath_run.mkdir(exist_ok=True, parents=True)

    filename = get_name_short(clean_name(test_name))

    ref_file = dirpath_ref / f"{filename}.{file_format}"
    run_file = dirpath_run / f"{filename}.{file_format}"

    component = gf.get_component(component)
    save_options = None
    if file_format == "oas":
        save_options = oasis_save_options()
    run_file = component.write_gds(gdspath=run_file, save_options=save_options)

    if not ref_file.exists():
        shutil.copy(run_file, ref_file)
        raise AssertionError(
            f"Reference GDS file for {test_name!r} not found. Writing to {ref_file!r}"
        )

    if filecmp.cmp(ref_file, run_file, shallow=False):
        return

    if diff(
        ref_file=ref_file,
        run_file=run_file,
        xor=xor,
        test_name=test_name,
        ignore_sliver_differences=ignore_sliver_differences,
        sliver_tolerance=sliver_tolerance,
        show=True,
    ):
        print(
            f"\ngds_run {filename!r} changed from gds_ref {str(ref_file)!r}\n"
            "You can check the differences in Klayout GUI or run XOR with\n"
            f"gf gds-diff --xor {ref_file} {run_file}\n"
        )
        try:
            overwrite(ref_file, run_file)
        except OSError as exc:
            raise GeometryDifference(
                "\n"
                f"{filename!r} changed from reference {str(ref_file)!r}. "
                "Run `pytest -s` to step and check differences in klayout GUI."
            ) from exc


def oasis_save_options() -> kdb.SaveLayoutOptions:
    """Returns save options for compact, deterministic OASIS reference files."""
    save_options = kf.save_layout_options()
    save_options.format = "OASIS"
    save_options.oasis_compression_level = 10
    save_options.oasis_strict_mode = True
    save_options.oasis_write_cblocks = False
    return save_options


def overwrite(ref_file: pathlib.Path, run_file: pathlib.Path) -> None:
    try:
        val = input("Save current GDS as the new reference (Y)? [Y/n]")
    except EOFError:
        raise GeometryDifference
    if val.upper().startswith("N"):
        raise GeometryDifference

    logger.info(f"deleting file {str(ref_file)!r}")
    ref_file.unlink()
    shutil.copy(run_file, ref_file)
    raise GeometryDifference


def read_top_cell(arg0: pathlib.Path) -> kf.DKCell:
    filename = get_name_short(clean_name(str(arg0)))

    # Read into a dedicated KCLayout so the file's cross-sections stay isolated.
    # Registering them into the global kf.kcl would pollute the process-wide
    # cross-section registry: an older file may store an enclosure under a name
    # that differs from the one current code generates for the same structure,
    # which under kfactory>=3 raises CrossSectionNamingConflictError and makes
    # subsequent GDS writes/reads in the same session non-deterministic. The
    # geometry XOR only needs the layout, not the global registry.
    kcl = KCLayout(name=filename)
    kcl.read(arg0)
    return kcl.dkcells[kcl.top_cell().name]
