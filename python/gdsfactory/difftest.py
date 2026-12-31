"""gdsfactory10's mirror of gdsfactory9's ``difftest.py``.

gdsfactory9's diff walks two KLayout layouts layer by layer and, to show the
result, builds an `old`/`new`/`xor` comparison cell: the old layout above, the
new one below, the XOR region between them, labelled. gdsfactory10 has no KLayout, so it
re-models the XOR on the Rust boolean and builds the same comparison cell —
flattened, because gdsfactory10's GDS writer writes a composite of two read top cells
only when it is flat — so `xor` and `diff` show which sliver is whose.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from pathlib import Path

    from gdsfactory._gdsf import Component


if TYPE_CHECKING:
    pass
import pathlib
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated

import gdsfactory as gf
from gdsfactory._migration import MirrorTypeDivergence, mirrors

__all__ = [
    "DiffResult",
    "GeometryDifference",
    "LayerDiff",
    "PathType",
    "SLIVER_IOU",
    "classify",
    "diff",
    "difftest",
    "overwrite",
    "read_top_cell",
    "report",
    "xor",
    "xor_metrics",
]


@dataclass
class DiffResult:
    """A geometry comparison result (gdsfactory9's ``DiffResult``)."""

    has_differences: bool
    layers: list = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.has_differences


class GeometryDifference(Exception):
    """Raised when two geometries differ (gdsfactory9's)."""


@dataclass
class LayerDiff:
    """One layer's difference (gdsfactory9's ``LayerDiff``)."""

    layer: tuple
    xor_area: float
    ref_area: float
    run_area: float
    iou: float
    bbox: tuple | None
    polygon_count_ref: int
    polygon_count_run: int
    present_in: str


# A path accepted by the diff helpers: a `pathlib.Path` or a string.
PathType = str | pathlib.Path


def _only(component: gf.Component, layer: tuple[int, int]) -> gf.Component:
    """A cell holding just `component`'s own polygons on `layer`."""
    piece = gf.Component()
    piece._copy_polygons_from(component, layer, layer)
    return piece


def _hierarchy_names(cell: gf.Component) -> set[str]:
    """The names of `cell` and every cell it places, at any depth."""
    names = set()
    pending = [cell]
    while pending:
        cell = pending.pop()
        if cell.name in names:
            continue
        names.add(cell.name)
        pending.extend(instance.cell for instance in cell.insts)
    return names


def _cell_names(path: str | pathlib.Path) -> set[str]:
    """The names of every cell defined in the layout file at `path`.

    A GDS file is scanned for its structure names (STRNAME records), so a
    reference file's cells are listed without resolving them as factories.
    Other formats fall back to walking the read hierarchy.
    """
    path = pathlib.Path(path)
    if path.suffix.lower() != ".gds":
        return _hierarchy_names(read_top_cell(path))
    data = path.read_bytes()
    names = set()
    position = 0
    while position + 4 <= len(data):
        length = int.from_bytes(data[position : position + 2], "big")
        if length < 4:
            break
        if data[position + 2] == 0x06:  # STRNAME
            raw = data[position + 4 : position + length]
            names.add(raw.rstrip(b"\0").decode("ascii", "replace"))
        position += length
    return names


def _xor_region(
    old: gf.Component,
    new: gf.Component,
    test_name: str,
) -> gf.Component:
    """The per-layer XOR of `old` and `new`, as one cell (`{test_name}_xor`).

    Both are flattened first: a placed child's polygons are not
    `polygons(layer)` on the parent, and a layer only one file has is that
    file's whole region.
    """
    from gdsfactory._gdsf import boolean

    old_flat = old.copy_anonymous()
    old_flat.flatten()
    new_flat = new.copy_anonymous()
    new_flat.flatten()
    cell = gf.Component(name=f"{test_name}_xor")
    for layer in sorted(set(old_flat.layers()) | set(new_flat.layers())):
        ref_only = _only(old_flat, layer)
        run_only = _only(new_flat, layer)
        cell._copy_polygons_from(boolean(ref_only, run_only, "xor"), layer, layer)
    return cell


def _comparison(
    old: gf.Component,
    new: gf.Component,
    test_name: str,
    *,
    region: gf.Component | None,
    stagger: bool,
) -> gf.Component:
    """gdsfactory9's `old`/`new`/`xor` comparison cell (`{test_name}_difftest`).

    The old layout above, the new one below (`stagger`), the XOR region between
    them, with `old`/`new`/`xor` labels on layer 1/0, separated by 10 µm as
    gdsfactory9 separates them. The cell is **flattened**: gdsfactory10's writer writes a
    composite of two read top cells only when it is flat, so it comes out one
    flat cell where gdsfactory9 keeps `{test_name}_old`/`_new`/`_xor` sub-cells.
    """
    dy = 10.0
    old_cell = old.copy_anonymous()
    old_cell.name = f"{test_name}_old"
    old_cell.flatten()
    new_cell = new.copy_anonymous()
    new_cell.name = f"{test_name}_new"
    new_cell.flatten()

    cell = gf.Component(name=f"{test_name}_difftest")
    old_ref = cell << old_cell
    new_ref = cell << new_cell
    if stagger:
        old_ref.movey(old_cell.ysize + dy)
        new_ref.movey(-old_cell.ysize - dy)
    cell.add_label((1, 0), x=old_ref.xmin, y=old_ref.ymax, text="old")
    cell.add_label((1, 0), x=new_ref.xmin, y=new_ref.ymax, text="new")
    if region is not None:
        region_ref = cell << region
        cell.add_label((1, 0), x=region_ref.xmin, y=region_ref.ymax, text="xor")
    cell.flatten()
    return cell


@mirrors(
    "gdsfactory.difftest.read_top_cell",
    alternative={"arg0": "path"},
    type_divergence={
        "return": "gdsfactory10 returns Component instead of gdsfactory9's kf.DKCell"
    },
)
def read_top_cell(
    path: Path,
) -> Annotated[
    Component,
    MirrorTypeDivergence(
        "gdsfactory10 returns Component instead of gdsfactory9's kf.DKCell"
    ),
]:
    """The top cell of a GDS file, as a `Component`.

    Re-modeled: gdsfactory9 reads into a dedicated KCLayout; gdsfactory10 finds the cell
    no other cell references, with the file's cells remembered so it can
    flatten.

    Args:
        path: Path.

    gdsfactory9 Args:
        arg0: [alternative -> path] Use `path` instead.

    Returns:
        [type_divergence: gdsfactory10 returns Component instead of gdsfactory9's kf.DKCell] Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.difftest import read_top_cell

        gf.write_gds([gf.components.straight(length=10)], "wg.gds")
        read_top_cell("wg.gds").plot()
        ```
    """
    from gdsfactory._gdsf import read_top_cell as _read_top_cell

    return _read_top_cell(str(path))


@mirrors(
    "gdsfactory.difftest.xor",
    type_divergence={
        "new": "gdsfactory10 has no kfactory KCLayout",
        "old": "gdsfactory10 has no kfactory KCLayout",
        "return": "gdsfactory10 returns Component instead of gdsfactory9's kf.DKCell",
    },
)
def xor(
    old: Annotated[
        gf.Component,
        MirrorTypeDivergence("gdsfactory10 has no kfactory KCLayout"),
    ],
    new: Annotated[
        gf.Component,
        MirrorTypeDivergence("gdsfactory10 has no kfactory KCLayout"),
    ],
    test_name: str = "",
    ignore_sliver_differences: bool | None = None,
    ignore_cell_name_differences: bool | None = None,
    ignore_label_differences: bool | None = None,
    stagger: bool = True,
    sliver_tolerance: int = 1,
) -> Annotated[
    Component,
    MirrorTypeDivergence(
        "gdsfactory10 returns Component instead of gdsfactory9's kf.DKCell"
    ),
]:
    """The XOR of two components, as gdsfactory9's.

    Re-modeled: `old` and `new` are `Component`s (not KCLayouts). An empty
    `xor_empty` comes back when the two have the same geometry, as gdsfactory9's
    does. `ignore_cell_name_differences=False` also compares the names of the
    cells in both hierarchies, so a renamed cell gives the comparison cell even
    when the geometry matches; `None` means gdsfactory9's default, `True`.

    `ignore_sliver_differences`, `ignore_label_differences` and
    `sliver_tolerance` are accepted and, as in gdsfactory9, do not change what
    `xor` returns: gdsfactory9 uses them only for the equivalence verdict it
    prints. A negative `sliver_tolerance` raises `ValueError`, as gdsfactory9's
    does.

    Args:
        old: [type_divergence: gdsfactory10 has no kfactory KCLayout] reference layout.
        new: [type_divergence: gdsfactory10 has no kfactory KCLayout] run layout.
        test_name: prefix for the new cell.
        ignore_sliver_differences: if True, ignores any sliver differences in the XOR result. If None (default), defers to the value set in CONF.difftest_ignore_sliver_differences.
        ignore_cell_name_differences: if True, ignores any cell name differences. If None (default), defers to the value set in CONF.difftest_ignore_cell_name_differences.
        ignore_label_differences: if True, ignores any label differences when run in XOR mode. If None (default) defers to the value set in CONF.difftest_ignore_label_differences.
        stagger: if True, staggers the old/new/xor views. If False, all three are overlaid.
        sliver_tolerance: tolerance in database units for sliver detection. Default is 1.

    Returns:
        [type_divergence: gdsfactory10 returns Component instead of gdsfactory9's kf.DKCell] Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.difftest import xor

        a = gf.components.straight(length=10)
        b = gf.components.straight(length=12)
        xor(a, b).plot()
        ```
    """
    if sliver_tolerance < 0:
        raise ValueError(f"{sliver_tolerance=} must be positive")
    if ignore_cell_name_differences is None:
        ignore_cell_name_differences = True
    region = _xor_region(old, new, test_name)
    same_names = ignore_cell_name_differences or _hierarchy_names(
        old
    ) == _hierarchy_names(new)
    if same_names and not region.layers() and float(region.area()) == 0.0:
        return gf.Component(name="xor_empty")
    return _comparison(old, new, test_name, region=region, stagger=stagger)


def _resolve_ignores(
    ignore_sliver: bool | None,
    ignore_cell_names: bool | None,
    ignore_labels: bool | None,
) -> tuple[bool, bool, bool]:
    """gdsfactory9's `CONF.difftest_*` defaults for the `None` spellings.

    gdsfactory10's `CONF` is a namespace gdsfactory10 never reads, so `None`
    means gdsfactory9's own default: slivers and labels count, cell names do not.
    """
    return (
        False if ignore_sliver is None else ignore_sliver,
        True if ignore_cell_names is None else ignore_cell_names,
        False if ignore_labels is None else ignore_labels,
    )


def _labels(component: gf.Component) -> Counter[tuple[str, int, int, int, int]]:
    """The multiset of `(text, x, y, layer, datatype)` labels, on the 1 nm grid."""

    return Counter(
        (text, round(x * 1000), round(y * 1000), layer, datatype)
        for text, x, y, layer, datatype in component.labels()
    )


def _is_sliver(
    region: gf.Component, layer: tuple[int, int], sliver_tolerance: float
) -> bool:
    """Whether an XOR region vanishes when shrunk by `sliver_tolerance` dbu.

    gdsfactory9's test: `region_xor.sized(-sliver_tolerance)` is empty. The
    region is shrunk by `sliver_tolerance` database units (1 nm each).
    """
    if sliver_tolerance == 0:
        return False
    shrunk = region.copy_anonymous()
    shrunk.offset(layer, -sliver_tolerance * 0.001)
    return not shrunk.polygon_contours(layer)


@mirrors("gdsfactory.difftest.diff")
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
    """Compare two GDS files, as gdsfactory9's `diff`.

    Each layer of either file is XORed (both flattened), so the result carries
    one `LayerDiff` per differing (or one-sided) layer, with its areas, IoU and
    `present_in`. The `DiffResult` is truthy when the files are not equivalent,
    by gdsfactory9's rules: a non-sliver XOR, a layer only one file has, a
    sliver unless `ignore_sliver_differences`, a label only one file has unless
    `ignore_label_differences`, and a cell name only one hierarchy has when
    `ignore_cell_name_differences=False`. A sliver is an XOR region that
    vanishes when shrunk by `sliver_tolerance` database units; it still gets a
    `LayerDiff`. `None` for an `ignore_*` flag means gdsfactory9's default
    (slivers and labels count, cell names do not). When the files differ,
    `out_file` writes gdsfactory9's `old`/`new`/`xor` comparison cell and `show`
    opens it. A negative `sliver_tolerance` raises `ValueError`.

    Args:
        ref_file: reference (old) file.
        run_file: run (new) file.
        xor: runs xor on every layer between old and run files.
        test_name: prefix for the new cell.
        ignore_sliver_differences: if True, ignores any sliver differences in the XOR result. If None (default), defers to the value set in CONF.difftest_ignore_sliver_differences.
        ignore_cell_name_differences: if True, ignores any cell name differences. If None (default), defers to the value set in CONF.difftest_ignore_cell_name_differences.
        ignore_label_differences: if True, ignores any label differences when run in XOR mode. If None (default) defers to the value set in CONF.difftest_ignore_label_differences.
        show: shows diff in klayout.
        stagger: if True, staggers the old/new/xor views. If False, all three are overlaid.
        out_file: if not None, saves the diff to the specified file.
        sliver_tolerance: tolerance in database units for sliver detection. Default is 1.

    Returns:
        Result of type `DiffResult`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.difftest import diff

        gf.write_gds([gf.components.straight(length=10)], "a.gds")
        gf.write_gds([gf.components.straight(length=12)], "b.gds")
        res = diff("a.gds", "b.gds")
        (res.has_differences, round(res.layers[0].xor_area, 3))
        ```
    """
    (
        ignore_sliver_differences,
        ignore_cell_name_differences,
        ignore_label_differences,
    ) = _resolve_ignores(
        ignore_sliver_differences,
        ignore_cell_name_differences,
        ignore_label_differences,
    )
    if sliver_tolerance < 0:
        raise ValueError(f"{sliver_tolerance=} must be positive")
    ref_file, run_file = pathlib.Path(ref_file), pathlib.Path(run_file)
    if ref_file == run_file:
        return DiffResult(has_differences=False)

    old = read_top_cell(ref_file)
    new = read_top_cell(run_file)
    equivalent = True
    # Cell names are compared on the hierarchies, before flattening: gdsfactory
    # maps cells by name unless it ignores names.
    old_names, new_names = _cell_names(ref_file), _cell_names(run_file)
    if ignore_cell_name_differences:
        for name in sorted(old_names - new_names):
            print(f"cell name differs {name}")
    else:
        for name in sorted(old_names - new_names):
            print(f"{name} only in old")
        for name in sorted(new_names - old_names):
            print(f"{name} only in new")
    if not ignore_cell_name_differences and old_names != new_names:
        equivalent = False
    # Compare the flattened geometry, as gdsfactory's klayout XOR does; a GDS
    # read remembers its own cells, so flattening needs no store.
    old.flatten()
    new.flatten()
    old_labels, new_labels = _labels(old), _labels(new)
    if old_labels - new_labels:
        print("Text only in old")
    if new_labels - old_labels:
        print("Text only in new")
    if not ignore_label_differences and old_labels != new_labels:
        equivalent = False

    if xor:
        from gdsfactory._gdsf import boolean

        layers = []
        for layer in sorted(set(old.layers()) | set(new.layers())):
            ref_only = _only(old, layer)
            run_only = _only(new, layer)
            ref_area = float(ref_only.area())
            run_area = float(run_only.area())
            if ref_area == 0.0:
                present_in = "run_only"
            elif run_area == 0.0:
                present_in = "ref_only"
            else:
                present_in = "both"
            xor_component = boolean(ref_only, run_only, "xor")
            xor_area = float(xor_component.area())
            if xor_area == 0.0 and present_in == "both":
                continue
            if present_in == "both":
                is_sliver = _is_sliver(xor_component, layer, sliver_tolerance)
                message = f"{test_name}: XOR difference on layer {layer[0]}/{layer[1]}"
                if is_sliver:
                    message += " (sliver)"
                    if not ignore_sliver_differences:
                        equivalent = False
                else:
                    equivalent = False
                print(message)
                # `xor_area` is the symmetric difference, so the intersection
                # is the two areas minus it, halved, and the union adds it back.
                intersection = (ref_area + run_area - xor_area) / 2
                union = ref_area + run_area - intersection
                iou = intersection / union if union > 0 else 1.0
            else:
                equivalent = False
                where = (
                    "only exists in updated cell"
                    if present_in == "run_only"
                    else "missing from updated cell"
                )
                print(f"{test_name}: layer {layer[0]}/{layer[1]} {where}")
                iou = 0.0
            (xmin, ymin), (xmax, ymax) = xor_component.dbbox()._bf()
            layers.append(
                LayerDiff(
                    layer=layer,
                    xor_area=xor_area,
                    ref_area=ref_area,
                    run_area=run_area,
                    iou=iou,
                    bbox=(xmin, ymin, xmax, ymax),
                    polygon_count_ref=len(ref_only.polygon_contours(layer)),
                    polygon_count_run=len(run_only.polygon_contours(layer)),
                    present_in=present_in,
                )
            )
        has_differences = not equivalent
        _write_or_show(
            has_differences, old, new, test_name, xor, stagger, out_file, show
        )
        return DiffResult(has_differences=has_differences, layers=layers)

    from gdsfactory._gdsf import boolean

    geometry_differs = any(
        float(boolean(_only(old, layer), _only(new, layer), "xor").area()) > 0.0
        for layer in sorted(set(old.layers()) | set(new.layers()))
    )
    # Without the XOR gdsfactory calls any non-identical layout a difference;
    # `ignore_label_differences` applies to the XOR mode only, as gdsfactory's.
    differ = not equivalent or geometry_differs or old_labels != new_labels
    _write_or_show(differ, old, new, test_name, False, stagger, out_file, show)
    return DiffResult(has_differences=differ)


def _write_or_show(
    differ: bool,
    old: gf.Component,
    new: gf.Component,
    test_name: str,
    xor: bool,
    stagger: bool,
    out_file: str | pathlib.Path | None,
    show: bool,
) -> None:
    """Write and/or show the comparison cell, when the files differ and asked."""
    if not differ or (out_file is None and not show):
        return
    region = _xor_region(old, new, test_name) if xor else None
    comparison = _comparison(old, new, test_name, region=region, stagger=stagger)
    if out_file is not None:
        gf.write_gds([comparison], str(out_file))
    if show:
        gf.show(comparison)


@mirrors("gdsfactory.difftest.overwrite")
def overwrite(ref_file: Path, run_file: Path) -> None:
    """Ask to overwrite a reference GDS, raising `GeometryDifference`, as gdsfactory9's.

    Uses the stdlib logger (gdsfactory10 has no kfactory logger).

    Args:
        ref_file: Ref file.
        run_file: Run file.

    Returns:
        None.

    Example:
        ```gdsf
        from unittest.mock import patch
        import gdsfactory as gf
        from gdsfactory.difftest import GeometryDifference, overwrite

        gf.write_gds([gf.components.straight(length=10)], "ref.gds")
        gf.write_gds([gf.components.straight(length=12)], "run.gds")
        try:
            with patch("builtins.input", return_value="n"):
                overwrite("ref.gds", "run.gds")
        except GeometryDifference as err:
            print(type(err).__name__)
        ```
    """
    import logging
    import shutil

    try:
        answer = input("Save current GDS as the new reference (Y)? [Y/n]")
    except (EOFError, OSError):
        # No interactive stdin (a captured or closed stream): keep the reference.
        raise GeometryDifference
    if answer.upper().startswith("N"):
        raise GeometryDifference

    logging.getLogger(__name__).info(f"deleting file {str(ref_file)!r}")
    ref_file.unlink()
    shutil.copy(run_file, ref_file)
    raise GeometryDifference


@mirrors("gdsfactory.difftest.difftest")
def difftest(
    component: Component,
    test_name: str | None = None,
    dirpath: Path | None = None,
    xor: bool = True,
    dirpath_run: Path | None = None,
    ignore_sliver_differences: bool | None = None,
    sliver_tolerance: int = 1,
) -> None:
    """GDS regression test for a component, as gdsfactory9's.

    The run GDS is written to `dirpath_run` as `get_name_short(clean_name(test_name))`
    and compared with the reference of the same name in `dirpath`. A missing
    reference is created from the run and the test fails with `AssertionError`;
    a byte-identical run passes without a diff; otherwise `diff` decides
    (slivers count unless `ignore_sliver_differences`, `sliver_tolerance` in
    database units) and a difference asks, through `overwrite`, whether to
    keep the run as the new reference, then raises `GeometryDifference`.

    gdsfactory9's `dirpath_run` defaults to its temp tree; gdsfactory10 has no global
    config, so it defaults to a temp directory, and only
    `dirpath` (the reference) must be given. gdsfactory9 also opens the
    comparison in KLayout (`show=True`); gdsfactory10 does not, so a test run never
    reaches for a viewer.

    Args:
        component: to test if it has changed.
        test_name: used to store the GDS file.
        dirpath: directory where reference files are stored.
        xor: runs XOR.
        dirpath_run: directory to store gds file generated by the test.
        ignore_sliver_differences: if True, ignores any sliver differences in the XOR result. If None (default), defers to the value set in CONF.difftest_ignore_sliver_differences.
        sliver_tolerance: tolerance in database units for sliver detection. Default is 1.

    Returns:
        None.

    Example:
        ```gdsf
        import pathlib
        import gdsfactory as gf
        from gdsfactory.difftest import difftest

        ref_dir = pathlib.Path("refs")
        ref_dir.mkdir(exist_ok=True)
        c = gf.components.straight(length=10)
        gf.write_gds([c], str(ref_dir / "straight_demo.gds"))
        difftest(c, test_name="straight_demo", dirpath=ref_dir)
        ```
    """
    import filecmp
    import shutil

    from gdsfactory.name import clean_name, get_name_short

    if dirpath is None:
        # gdsfactory9 defaults to its global `PATH.gds_ref`; gdsfactory10 has no global
        # config, but a test harness may install a `PATH` shim
        # on `gdsfactory.config`, so use it when present.
        from gdsfactory import config as _config

        _path = vars(_config).get("PATH")
        dirpath = getattr(_path, "gds_ref", None)
    if dirpath is None:
        raise NotImplementedError(
            "gdsfactory10 has no default GDS reference path; pass dirpath"
        )
    if dirpath_run is None:
        dirpath_run = pathlib.Path(tempfile.gettempdir()) / "gdsf-difftest"
    # As gdsfactory: a component without a function name (a YAML-built one)
    # is filed as `None_<name>`.
    test_name = test_name or (
        f"{component.function_name}_{component.name}"
        if hasattr(component, "function_name")
        and component.name != component.function_name
        else f"{component.name}"
    )
    filename = get_name_short(clean_name(test_name))
    dirpath = pathlib.Path(dirpath)
    dirpath_run = pathlib.Path(dirpath_run)
    dirpath.mkdir(parents=True, exist_ok=True)
    dirpath_run.mkdir(parents=True, exist_ok=True)
    ref_path = dirpath / f"{filename}.gds"
    run_path = dirpath_run / f"{filename}.gds"

    from gdsfactory._gdsf import write_gds
    from gdsfactory._session import _store

    # The current store, not a fresh one: the component's children live there.
    write_gds(_store(), [component], str(run_path))
    if not ref_path.exists():
        shutil.copy(run_path, ref_path)
        raise AssertionError(
            f"Reference GDS file for {test_name!r} not found. Writing to {ref_path!r}"
        )
    if filecmp.cmp(ref_path, run_path, shallow=False):
        return None
    if diff(
        ref_file=ref_path,
        run_file=run_path,
        xor=xor,
        test_name=test_name,
        ignore_sliver_differences=ignore_sliver_differences,
        sliver_tolerance=sliver_tolerance,
    ):
        print(
            f"\ngds_run {filename!r} changed from gds_ref {str(ref_path)!r}\n"
            "You can check the differences in Klayout GUI or run XOR with\n"
            f"gf gds-diff --xor {ref_path} {run_path}\n"
        )
        # gdsfactory10's `overwrite` turns a closed stdin (pytest's capture) into a bare
        # `GeometryDifference`; the message is gdsfactory's for that case.
        try:
            overwrite(ref_path, run_path)
        except (OSError, GeometryDifference) as exc:
            raise GeometryDifference(
                "\n"
                f"{filename!r} changed from reference {str(ref_path)!r}. "
                "Run `pytest -s` to step and check differences in klayout GUI."
            ) from exc
    return None


#: A cell is **diverged slightly** when every differing layer is present on both
#: sides and the least IoU is at or above this. Small, because it separates a
#: sliver — a region-op join — from a mis-transcription, not a good match from a
#: bad one.
SLIVER_IOU = 0.99


class _LayerMetric(TypedDict):
    layer: int
    datatype: int
    xor_area: float
    union_area: float
    iou: float


class _XorMetrics(TypedDict):
    xor_area: float
    union_area: float
    intersection_area: float
    iou: float
    xor_polygons: int
    layers: list[_LayerMetric]


def xor_metrics(a: gf.Component, b: gf.Component) -> _XorMetrics:
    """How far two components are apart: XOR, union and intersection areas.

    Returns `xor_area`, `union_area` and `intersection_area` (µm²), `iou` (the
    intersection over the union, in `[0, 1]`), `xor_polygons` and a per-layer
    breakdown under `layers` (`layer`, `datatype`, `xor_area`, `union_area`,
    `iou`). Each operand is flattened first. A gdsfactory10 addition with no gdsfactory9
    counterpart; it reports the similarity beside `classify`'s verdict.
    """
    import json

    from gdsfactory._gdsf import component_xor_metrics

    return json.loads(component_xor_metrics(a, b))


def classify(
    ref_file: str | pathlib.Path,
    run_file: str | pathlib.Path,
    *,
    tolerance: float = SLIVER_IOU,
) -> tuple[str, DiffResult]:
    """Bucket a run against a reference.

    `identical` is an empty XOR; `diverged` is slivers only — every differing
    layer present on both sides and the least IoU at or above `tolerance`;
    `different` is anything else. The same [`diff`] a `difftest` fails on, read
    for a port's summary rather than raised.

    """
    result = diff(ref_file, run_file, xor=True)
    if not result:
        return "identical", result
    layers = result.layers
    if (
        layers
        and all(layer.present_in == "both" for layer in layers)
        and min(layer.iou for layer in layers) >= tolerance
    ):
        return "diverged", result
    return "different", result


def report(
    cases: Mapping[str, gf.Component | Callable[[], gf.Component]],
    references: str | pathlib.Path,
    *,
    gaps: Mapping[str, str] | None = None,
    tolerance: float = SLIVER_IOU,
    oracle: Mapping[str, object] | None = None,
    phase: str | None = None,
    out: str | pathlib.Path | None = None,
) -> dict[str, object]:
    """Grade every case against `references` and return the progress ledger.

    The acceptance a port reports: `cases` is a name →
    zero-argument factory, `references` the frozen oracle's directory, `gaps` a
    name → reason for the divergences already recorded, and `out` writes the
    ledger as JSON. A build or read that raises is `failing`; a reference that
    is missing is `failing` too. A cell that moved *backwards* since the ledger
    already at `out` is a `regression`.

    """
    import contextlib
    import datetime
    import json
    import pathlib
    import tempfile

    from gdsfactory._gdsf import write_gds
    from gdsfactory._session import _store

    references = pathlib.Path(references)
    rank = {"identical": 0, "diverged": 1, "different": 2, "failing": 3}
    graded = {}
    divergences = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        run_dir = pathlib.Path(tmp_dir) / "gdsf-report"
        for name in sorted(cases):
            ref = references / f"{name}.gds"
            try:
                case = cases[name]
                component = case() if callable(case) else case
                run = run_dir / f"{name}.gds"
                run.parent.mkdir(parents=True, exist_ok=True)
                write_gds(_store(), [component], str(run))
                if not ref.exists():
                    bucket, why = "failing", f"no reference at {ref}"
                else:
                    with contextlib.redirect_stdout(None):
                        bucket, _ = classify(ref, run, tolerance=tolerance)
                    why = None
            except Exception as exc:  # a build or read error is `failing`
                bucket, why = "failing", f"{type(exc).__name__}: {exc}"
            graded[name] = bucket
            if bucket != "identical":
                divergences.append(
                    {
                        "cell": name,
                        "bucket": bucket,
                        "reason": (gaps or {}).get(name) or why or "",
                    }
                )

    previous = None
    if out is not None and pathlib.Path(out).exists():
        previous = json.loads(pathlib.Path(out).read_text(encoding="utf-8"))
    before = {d["cell"]: d["bucket"] for d in (previous or {}).get("divergences", [])}
    regressions = [
        {"cell": name, "was": before.get(name, "identical"), "now": bucket}
        for name, bucket in sorted(graded.items())
        if rank[bucket] > rank[before.get(name, "identical")]
    ]

    ledger = {
        "oracle": oracle or {"references": len(list(references.glob("*.gds")))},
        "phase": phase,
        "updated": datetime.datetime.now(datetime.timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "buckets": {
            bucket: sum(1 for value in graded.values() if value == bucket)
            for bucket in ("identical", "diverged", "different", "failing")
        },
        "divergences": divergences,
        "regressions": regressions,
    }
    if out is not None:
        pathlib.Path(out).write_text(
            json.dumps(ledger, indent=2) + "\n", encoding="utf-8"
        )
    return ledger
