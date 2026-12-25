"""The `Component` methods the package attaches to the extension's type: writing and reading, plotting and showing, virtual
instances, and the spec normalization, JSON cleaning and `trimesh` scene the
extension cannot do without the package. Importing this module attaches them.

"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, Never, TypedDict, TypeGuard, Unpack, cast

from gdsfactory import _gdsf, _progress, kdb
from gdsfactory._gdsf import Component, Instance, Port, read_gds, read_top_cell
from gdsfactory._resolve import get_component
from gdsfactory._show import plot, show
from gdsfactory._write import _warn_oasis_through_gds, _write_layout

if TYPE_CHECKING:
    import numpy.typing as npt
    import trimesh

    import gdsfactory.typings as gt
    from gdsfactory.technology import LayerStack, LayerViews


class BBoxPoint(NamedTuple):
    """A snapshot of a bounding-box point in micrometers."""

    x: float
    y: float

    def offset(self, dx: float = 0, dy: float = 0) -> BBoxPoint:
        """Return a translated point without moving the component or instance."""
        return BBoxPoint(self.x + dx, self.y + dy)


# Short name, long name, horizontal and vertical positions (min, mid, max).
# The existing center property stays native. The stub generator reads this table too.
_BBOX_POINTS = (
    ("nw", "north_west", 0, 2),
    ("cn", "center_north", 1, 2),
    ("ne", "north_east", 2, 2),
    ("cw", "center_west", 0, 1),
    ("c", "center", 1, 1),
    ("ce", "center_east", 2, 1),
    ("sw", "south_west", 0, 0),
    ("cs", "center_south", 1, 0),
    ("se", "south_east", 2, 0),
)


def _install_bbox_point(short: str, name: str, col: int, row: int) -> None:
    def get(owner: Component | Instance) -> BBoxPoint:
        (left, bottom), (right, top) = owner.bbox
        return BBoxPoint(
            (left, (left + right) / 2, right)[col],
            (bottom, (bottom + top) / 2, top)[row],
        )

    def move(owner: Instance, target: tuple[float, float]) -> None:
        # move accepts None as a *relative* move, never a valid assignment.
        if target is None:
            raise TypeError("expected an (x, y) point")
        owner.move(get(owner), target)

    point = property(get, doc=f"The {name.replace('_', ' ')} bounding-box point in µm.")
    movable = point.setter(move)
    for key in (short, name):
        if key != "center":
            setattr(Component, key, point)
            setattr(Instance, key, movable)


for _spec in _BBOX_POINTS:
    _install_bbox_point(*_spec)


def _port_info_error(*args: object, **kwargs: object) -> Never:
    raise TypeError("Port.info is read-only; use Component.set_port_info(name, info)")


# Preserve JSON serialization, list equality and the native dict/list input
# contract. A mapping proxy alone would also leave nested writes silent.
class _PortInfo(dict[str, object]):
    __setitem__ = __delitem__ = __ior__ = _port_info_error
    clear = pop = popitem = setdefault = update = _port_info_error

    def __reduce__(self) -> tuple:
        # Explicit copies are ordinary containers the caller can edit.
        return dict, (dict(self),)


class _PortList(list[object]):
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _port_info_error
    append = clear = extend = insert = pop = remove = reverse = sort = _port_info_error

    def __reduce__(self) -> tuple:
        return list, (list(self),)


def _freeze_info(value: object) -> object:
    if isinstance(value, dict):
        return _PortInfo((k, _freeze_info(v)) for k, v in value.items())
    if isinstance(value, list):
        return _PortList(_freeze_info(v) for v in value)
    return value


def _port_info(self: Port, getter: property = Port.info) -> object:
    """Read-only metadata snapshot. Use Component.set_port_info to replace it."""
    return _freeze_info(getter.__get__(self, Port))


# The generated stub already exposes the read-only property.
if not TYPE_CHECKING:
    Port.info = property(_port_info)


def _component_write(
    self: Component,
    filename: str | pathlib.Path,
    *,
    format: str = "",
    parameterized_names: bool = True,
    project_prefix: bool = True,
    max_name_length: int | None = None,
    on_name_collision: str = "suffix",
    with_metadata: bool = True,
    strict_foreign: bool = False,
) -> pathlib.Path:
    """gdsfactory10's canonical `Component.write(filename)`: write this component to
    `filename`, choosing GDSII or OASIS from its extension (`format` overrides,
    as gdsfactory/kfactory's autoformatting write does). Returns the path.

    A generated name is already a structure name: encoded and capped at 32
    characters, the GDSII structure-name limit. Every structure name is
    printable ASCII without spaces, the OASIS n-string set; whitespace,
    control characters and non-ASCII characters in a kept name become `_`.
    With a project prefix (`project_prefix`, default true) a generated name
    carries KLayout's `library.cell` dot, which a strict dataprep rule rejects:
    pass `project_prefix=False`, or `max_name_length=64` for another budget,
    which restricts every structure name to alphanumeric/underscore characters.
    `on_name_collision="error"` rejects collisions instead of adding suffixes.
    For geometry-only delivery set `with_metadata=False` to omit ports, settings
    and info, including the special GDS context structure. These options affect
    the output file only: the component's own `.name` keeps the default cap.
    """
    import pathlib

    path = pathlib.Path(filename)
    _write_layout(
        [self],
        path,
        format=format,
        parameterized_names=parameterized_names,
        project_prefix=project_prefix,
        max_name_length=max_name_length,
        on_name_collision=on_name_collision,
        with_metadata=with_metadata,
        strict_foreign=strict_foreign,
    )
    return path


def _component_write_gds(
    self: Component,
    gdspath: str | pathlib.Path | None = None,
    gdsdir: str | pathlib.Path | None = None,
    save_options: object = None,
    with_metadata: bool = True,
    exclude_layers: Sequence[gt.LayerSpec] | None = None,
    no_empty_cells: bool = False,
    deduplicate_cell_names: bool = True,
    max_name_length: int | None = None,
) -> pathlib.Path:
    """gdsfactory9's `Component.write_gds(gdspath=None, gdsdir=None, ...)`: write
    this component as GDSII and return the path, delegating to
    `Component.write`.

    `save_options.write_context_info=False` maps to `with_metadata=False`, and
    `save_options.gds2_max_cellname_length` (other than KLayout's 32000 default)
    maps to `max_name_length`; a value below 10 is ignored with a
    `GdsfDivergenceWarning`. `exclude_layers`, `no_empty_cells` and
    `deduplicate_cell_names=False` are not implemented by gdsfactory10 and warn
    with `GdsfDivergenceWarning` when passed. `max_name_length` is
    gdsfactory10's spelling for the structure-name budget."""
    import pathlib
    import tempfile
    import warnings

    from gdsfactory._migration import GdsfDivergenceWarning

    if gdspath is not None and gdsdir is not None:
        warnings.warn("gdspath and gdsdir have both been specified; gdsdir is ignored")
    if gdspath is not None:
        path = pathlib.Path(gdspath)
    elif gdsdir is not None:
        path = pathlib.Path(gdsdir) / f"{self.name}.gds"
    else:
        path = pathlib.Path(tempfile.gettempdir()) / f"{self.name}.gds"

    def option(name: str, default: object) -> object:
        if save_options is None:
            return default
        if isinstance(save_options, Mapping):
            return save_options.get(name, default)
        return getattr(save_options, name, default)

    warned: set[str] = set()

    def warn_ignored(name: str) -> None:
        if name not in warned:
            warned.add(name)
            warnings.warn(
                f"Component.write_gds: {name} is not implemented by gdsfactory10 yet; ignoring it",
                GdsfDivergenceWarning,
                stacklevel=3,
            )

    if exclude_layers:
        warn_ignored("exclude_layers")
    if no_empty_cells:
        warn_ignored("no_empty_cells")
    if not deduplicate_cell_names:
        warn_ignored("deduplicate_cell_names=False")
    if save_options is not None:
        if option("no_empty_cells", False):
            warn_ignored("no_empty_cells")
        if not option("write_context_info", True):
            with_metadata = False
        option_length = option("gds2_max_cellname_length", None)
        if (
            max_name_length is None
            and isinstance(option_length, int)
            and not isinstance(option_length, bool)
            and 0 < option_length < 32000
        ):
            if option_length < 10:
                warnings.warn(
                    f"Component.write_gds: save_options.gds2_max_cellname_length={option_length} "
                    "is below gdsfactory10's minimum 10; ignoring it",
                    GdsfDivergenceWarning,
                    stacklevel=3,
                )
            else:
                max_name_length = option_length
    _warn_oasis_through_gds(path)
    return _component_write(
        self,
        path,
        format="gds",
        max_name_length=max_name_length,
        with_metadata=with_metadata,
    )


def _component_write_oas(
    self: Component,
    oaspath: str | pathlib.Path | None = None,
    oasdir: str | pathlib.Path | None = None,
    *,
    parameterized_names: bool = True,
    project_prefix: bool = True,
    max_name_length: int | None = None,
    on_name_collision: str = "suffix",
    with_metadata: bool = True,
    strict_foreign: bool = False,
) -> pathlib.Path:
    """Write this component as OASIS and return the path (a gdsfactory10 addition),
    delegating to `Component.write` with the same naming and metadata options."""
    import pathlib
    import tempfile
    import warnings

    if oaspath is not None and oasdir is not None:
        warnings.warn("oaspath and oasdir have both been specified; oasdir is ignored")
    if oaspath is not None:
        path = pathlib.Path(oaspath)
    elif oasdir is not None:
        path = pathlib.Path(oasdir) / f"{self.name}.oas"
    else:
        path = pathlib.Path(tempfile.gettempdir()) / f"{self.name}.oas"
    return _component_write(
        self,
        path,
        format="oas",
        parameterized_names=parameterized_names,
        project_prefix=project_prefix,
        max_name_length=max_name_length,
        on_name_collision=on_name_collision,
        with_metadata=with_metadata,
        strict_foreign=strict_foreign,
    )


def _component_read(
    cls: type[Component],
    path: str | pathlib.Path,
    cellname: str | None = None,
    *,
    with_metadata: bool = True,
) -> _gdsf.Component:
    """gdsfactory10's canonical `Component.read(path)`: read a `.gds` or `.oas` file
    and return a `Component`, the format taken from the file's bytes.

    `cellname` selects one cell; the default is the top cell (the one no other
    cell references, most elements when several qualify). A missing name is a
    `ValueError`. It is a classmethod: gdsfactory9's instance `read` merges into
    an existing cell, which gdsfactory10's realized components do not do.
    """
    if not with_metadata:
        import warnings

        warnings.warn(
            "Reading geometry only: discarding ports, settings and info", stacklevel=2
        )
    if cellname is None:
        return read_top_cell(str(path), with_metadata)
    for cell in read_gds(str(path), with_metadata):
        if cell.cell_name() == cellname:
            return cell
    raise ValueError(f"cellname {cellname!r} not in {path}")


Component.write = _component_write
Component.write_gds = _component_write_gds
Component.write_oas = _component_write_oas
Component.read = classmethod(_component_read)


# What the extension cannot do without the package is attached here, in front of
# its method: spec normalization, the
# `trimesh` scene and JSON cleaning.
#
_rust_add_rectangle = Component.add_rectangle
_rust_add_polygon = Component.add_polygon
_rust_add_path = Component.add_path
_rust_add_port = Component.add_port
_rust_fill = Component.fill
_rust_to_dict = Component.to_dict


def _component_add_rectangle(
    self: Component,
    layer: gt.LayerSpec | int,
    x0: float | kdb.Box | kdb.DBox,
    y0: float | None = None,
    x1: float | None = None,
    y1: float | None = None,
) -> None:
    """Draw a Box (DBU), a DBox (µm), or four scalar coordinates (µm)."""
    if isinstance(x0, (kdb.Box, kdb.DBox)):
        if y0 is not None or x1 is not None or y1 is not None:
            raise TypeError("pass a box or four coordinates, not both")
        if isinstance(x0, kdb.Box):
            to_um = self.kcl.to_um
            _rust_add_rectangle(self, layer, *(to_um(v) for v in x0))
        else:
            _rust_add_rectangle(self, layer, *x0)
    elif y0 is not None and x1 is not None and y1 is not None:
        _rust_add_rectangle(self, layer, x0, y0, x1, y1)
    else:
        raise TypeError("add_rectangle needs a Box, a DBox or four coordinates")


def _component_add_path(
    self: Component, layer: gt.LayerSpec | int, width: float, points: npt.ArrayLike
) -> None:
    _rust_add_path(self, layer, width, kdb._points_um(points))


_component_add_path.__doc__ = _rust_add_path.__doc__


class PolygonContours(NamedTuple):
    """One exterior and its own holes, as closed contours in microns."""

    exterior: tuple[tuple[float, float], ...]
    holes: tuple[tuple[tuple[float, float], ...], ...]


def _component_polygon_contours(
    self: Component, layer: gt.LayerSpec | int, *, exact: bool = False
) -> list[PolygonContours]:
    """Return immutable snapshots of local polygons and stroked paths, without merging.

    Use exact=True for unrounded coordinates. Flatten a copy for child geometry.
    """
    return [
        PolygonContours(tuple(shell), tuple(tuple(h) for h in holes))
        for shell, *holes in self._polygon_contours(layer, exact=exact)
    ]


def _component_add_polygon(
    self: Component, points: object, layer: object, *, holes: Sequence[object] = ()
) -> None:
    """Draw (points, layer) or (layer, points). Only kdb integer geometry uses DBU."""
    # Dispatch before NumPy erases the point types. An ordinary layer pair
    # contains two integers, never pairs of coordinates.
    if isinstance(points, (int, str, _gdsf.LayerValue)) or (
        isinstance(points, tuple) and len(points) == 2 and isinstance(points[0], int)
    ):
        points, layer = layer, points

    if len(holes):
        import numpy as np

        contours = [points, *holes]
        tags = [isinstance(r, (list, tuple)) and kdb._dbu_points(r) for r in contours]
        if any(tags) and not all(tags):
            raise ValueError("cannot mix DBU and micron points in one polygon")
        runs = []
        for i, contour in enumerate(contours):
            array = np.asarray(contour, dtype=float)
            if array.ndim != 2 or array.shape[1] != 2:
                raise ValueError(f"polygon contour {i} must have shape (n, 2)")
            if tags[0]:
                array = array * self.kcl.to_um(1)
            runs.append([tuple(p) for p in array.tolist()])
        self._add_contours(cast("gt.LayerSpec | int", layer), runs)
        return
    _rust_add_polygon(self, kdb._points_um(points), cast("gt.LayerSpec | int", layer))


def _is_spec(value: object) -> TypeGuard[str | dict[str, object]]:
    """Whether `value` is a name or gdsfactory9's dict spec, not an object, a
    factory or a stored kind-tagged reference."""
    return isinstance(value, str) or (isinstance(value, dict) and "kind" not in value)


def _component_add_port(
    self: Component,
    name: str | None = None,
    x: float | None = None,
    y: float | None = None,
    angle: float | None = None,
    cross_section: gt.CrossSectionSpec | None = None,
    *,
    port: _gdsf.Port | None = None,
    center: tuple[float, float] | None = None,
    width: float | None = None,
    orientation: float | None = None,
    layer: gt.LayerSpec | int | None = None,
    port_type: str | None = None,
    keep_mirror: bool | None = None,
    mirror: bool | None = None,
    domain: str | None = None,
    info: dict[str, object] | None = None,
) -> _gdsf.Port:
    if _is_spec(cross_section):
        from gdsfactory.pdk import get_cross_section

        cross_section = get_cross_section(cross_section)
    return _rust_add_port(
        self,
        name,
        x,
        y,
        angle,
        cross_section,
        port=port,
        center=center,
        width=width,
        orientation=orientation,
        layer=layer,
        port_type=port_type,
        keep_mirror=keep_mirror,
        mirror=mirror,
        domain=domain,
        info=info,
    )


_component_add_port.__doc__ = _rust_add_port.__doc__


def _component_fill(
    self: Component,
    fill_cell: gt.ComponentSpecOrComponent,
    fill_layers: Sequence[gt.LayerSpec] | None = None,
    fill_regions: Sequence[Sequence[tuple[float, float]]] | None = None,
    exclude_layers: Sequence[gt.LayerSpec] | None = None,
    exclude_regions: Sequence[Sequence[tuple[float, float]]] | None = None,
    n_threads: int | None = None,
    tile_size: tuple[float, float] | None = None,
    row_step: tuple[float, float] | None = None,
    col_step: tuple[float, float] | None = None,
    x_space: float = 0.0,
    y_space: float = 0.0,
    tile_border: tuple[float, float] | None = None,
    multi: bool = False,
) -> None:
    with _progress.fill():
        if _is_spec(fill_cell):
            fill_cell = get_component(fill_cell)
        return _rust_fill(
            self,
            fill_cell,
            fill_layers,
            fill_regions,
            exclude_layers,
            exclude_regions,
            n_threads,
            tile_size,
            row_step,
            col_step,
            x_space,
            y_space,
            tile_border,
            multi,
        )


_component_fill.__doc__ = _rust_fill.__doc__


def _component_to_dict(
    self: Component, with_ports: bool = False, *, exclude_none: bool = True
) -> dict[str, object]:
    """gdsfactory9's `Component.to_dict`: the component's `name`, `info` and
    `settings` as a plain dict, its ports when asked; `info` is cleaned for JSON
    (a float rounds to `serialization_max_digits`), as gdsfactory9's is."""
    from gdsfactory.serialization import clean_value_json

    data = _rust_to_dict(self, with_ports, exclude_none=exclude_none)
    data["info"] = clean_value_json(data["info"])
    return data


def _component_to_3d(self: Component) -> trimesh.Scene:
    """gdsfactory9's `Component.to_3d`: a `trimesh.Scene` of the layer stack."""
    from gdsfactory.export.to_3d import to_3d

    return to_3d(self)


if not TYPE_CHECKING:
    Component.add_rectangle = _component_add_rectangle
    Component.add_polygon = _component_add_polygon
    Component.add_path = _component_add_path


Component.polygon_contours = _component_polygon_contours

Component.add_port = _component_add_port
Component.fill = _component_fill
Component.to_dict = _component_to_dict
Component.to_3d = _component_to_3d


class VirtualInstance:
    """A **virtual** instance: connectivity without geometry, gdsfactory9's `VInstance`. It is part of a circuit's netlist and
    placed nowhere.

    """

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"VirtualInstance({self.name!r})"


def _component_vinsts(self: Component) -> list[VirtualInstance]:
    """A composed circuit's virtual instances, as gdsfactory9's `Component.vinsts`."""
    circuit = self.get_circuit()
    return [
        VirtualInstance(instance["name"])
        for instance in circuit.get("instances", [])
        if instance.get("virtual_")
    ]


Component.vinsts = property(_component_vinsts)


# gdsfactory9's `Component.base`: the underlying cell. gdsfactory10 has no kfactory layout,
# so it is the component itself, shared per cell key — two calls with the same
# parameters see the same base.
_bases: dict[int, Component] = {}


def _component_base(self: Component) -> _gdsf.Component:
    key = self.key
    if not key:
        # An anonymous component has no store key, so there is nothing to share
        # a base with: every anonymous cell would otherwise alias the first one
        # a caller asked about.
        return self
    base = _bases.get(key)
    if base is None:
        base = self
        _bases[key] = base
    return base


Component.base = property(_component_base)


class _PlotOptions(TypedDict, total=False):
    out: str | pathlib.Path | None
    layer_views: LayerViews | None
    layer_stack: LayerStack | None
    width: float | None
    height: float | None
    pixel_size: float | None
    margin: float | None
    theme: str
    depth: int | None
    show: bool | None


def _component_plot(
    self: Component,
    ax: object = None,
    return_fig: bool = True,
    pixel_buffer_options: gt.PixelBufferOptions | None = None,
    **kwargs: Unpack[_PlotOptions],
) -> bytes:
    """gdsfactory9's `Component.plot`: draw the component.

    Renders through `gdsfactory.plot` — the headless `gdsf-scene` renderer — and
    returns a rich `_Png` the notebook shows inline (so `c.plot()` works with
    no matplotlib), while `show=False`/`out=` give the compact bytes.
    gdsfactory9's `ax` and `return_fig` are accepted for compatibility but not
    carried, and a `pixel_buffer_options` `width`/`height` becomes `gdsfactory.plot`'s
    pixel size.
    """
    options = pixel_buffer_options or {}
    if options.get("width") is not None:
        kwargs.setdefault("width", options["width"])
    if options.get("height") is not None:
        kwargs.setdefault("height", options["height"])
    return plot(self, **kwargs)


Component.plot = _component_plot


def _component_repr_mimebundle(
    self: Component,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
) -> dict[str, object] | None:
    """A component is its own picture in a notebook.

    A cell ending in a bare `c` shows what `c.plot()` would: the PNG, its
    `<img>` and the layout the gdsfactory10 notebook pane draws with a layer selector.
    A render that fails gives no bundle, so the cell shows the plain `repr`.
    """
    try:
        return plot(self)._bundle()
    except Exception:
        return None


Component._repr_mimebundle_ = _component_repr_mimebundle


_rust_get_netlist = Component.get_netlist


def _component_get_netlist(
    self: Component,
    recursive: bool = False,
    *,
    component_names: str = "fqn",
    **kwargs: object,
) -> Mapping[str, object]:
    """gdsfactory9's `Component.get_netlist`: the netlist from the recorded
    circuit.

    Routes to `gdsfactory.get_netlist.get_netlist` (or `get_netlist_recursive`
    when `recursive`), so gdsfactory9's keyword arguments are honored or warned
    about there rather than silently dropped. `netlist_namer` applies only to
    a recursive netlist, as gdsfactory9's. gdsfactory10's `component_names` (`"fqn"` or
    the lossy `"leaf"`) applies to a flat netlist.
    """
    from gdsfactory.get_netlist import get_netlist, get_netlist_recursive

    if recursive:
        if component_names != "fqn":
            raise ValueError(
                "component_names applies to a flat netlist; pass component_namer "
                "for a recursive one"
            )
        return get_netlist_recursive(self, **kwargs)
    kwargs.pop("netlist_namer", None)
    return get_netlist(self, component_names=component_names, **kwargs)


Component.get_netlist = _component_get_netlist


def _component_show(
    self: Component,
    *,
    target: str = "gdsf",
    layer_stack: str | pathlib.Path | None = None,
    wait: bool = False,
    connectivity: bool | dict[str, object] | None = None,
    lyrdb: str | pathlib.Path | None = None,
    l2n: str | pathlib.Path | None = None,
    technology: str | None = None,
    keep_position: bool = True,
    set_technology: bool = True,
    file_format: str = "gds",
) -> str | bytes:
    """gdsfactory9's `Component.show`: show this component.

    The `"gdsf"` target (the default) prefers a running host application on the same store
    and otherwise opens the standalone viewer; see `gdsfactory.show` for the targets
    and their arguments, including the KLayout-only `lyrdb`, `l2n`,
    `technology`, `set_technology` and `file_format`.
    """
    return show(
        self,
        target=target,
        layer_stack=layer_stack,
        wait=wait,
        connectivity=connectivity,
        lyrdb=lyrdb,
        l2n=l2n,
        technology=technology,
        keep_position=keep_position,
        set_technology=set_technology,
        file_format=file_format,
    )


Component.show = _component_show
