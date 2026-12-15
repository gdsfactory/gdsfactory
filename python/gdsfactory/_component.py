"""The `Component` methods the package attaches to the extension's type: writing and reading, plotting and showing, virtual
instances, and the spec normalization, JSON cleaning and `trimesh` scene the
extension cannot do without the package. Importing this module attaches them.

"""

from __future__ import annotations

from gdsfactory import _progress
from gdsfactory._gdsf import Component
from gdsfactory._gdsf import read_gds
from gdsfactory._gdsf import read_top_cell
from gdsfactory._resolve import get_component
from gdsfactory._write import _warn_oasis_through_gds, _write_layout
from gdsfactory._show import plot, show


def _component_write(
    self,
    filename,
    *,
    format: str = "",
    parameterized_names: bool = True,
    project_prefix: bool = True,
):
    """gdsfactory10's canonical `Component.write(filename)`: write this component to
    `filename`, choosing GDSII or OASIS from its extension (`format` overrides,
    as gdsfactory/kfactory's autoformatting write does). Returns the path."""
    import pathlib

    path = pathlib.Path(filename)
    _write_layout(
        [self],
        path,
        format=format,
        parameterized_names=parameterized_names,
        project_prefix=project_prefix,
    )
    return path


def _component_write_gds(
    self,
    gdspath=None,
    gdsdir=None,
    save_options=None,
    with_metadata=True,
    exclude_layers=None,
    no_empty_cells=False,
    deduplicate_cell_names=True,
):
    """gdsfactory9's `Component.write_gds(gdspath=None, gdsdir=None, ...)`: write
    this component as GDSII and return the path, delegating to
    `Component.write`. The save options are not honored."""
    import pathlib
    import tempfile
    import warnings

    if gdspath is not None and gdsdir is not None:
        warnings.warn("gdspath and gdsdir have both been specified; gdsdir is ignored")
    if gdspath is not None:
        path = pathlib.Path(gdspath)
    elif gdsdir is not None:
        path = pathlib.Path(gdsdir) / f"{self.name}.gds"
    else:
        path = pathlib.Path(tempfile.gettempdir()) / f"{self.name}.gds"
    _warn_oasis_through_gds(path)
    return _component_write(self, path, format="gds")


def _component_write_oas(
    self,
    oaspath=None,
    oasdir=None,
    **kwargs,
):
    """Write this component as OASIS and return the path (a gdsfactory10 addition),
    delegating to `Component.write`."""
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
    return _component_write(self, path, format="oas")


def _component_read(cls, path, cellname=None):
    """gdsfactory10's canonical `Component.read(path)`: read a `.gds` or `.oas` file
    and return a `Component`, the format taken from the file's bytes.

    `cellname` selects one cell; the default is the top cell (the one no other
    cell references, most elements when several qualify). A missing name is a
    `ValueError`. It is a classmethod: gdsfactory9's instance `read` merges into
    an existing cell, which gdsfactory10's realized components do not do.
    """
    if cellname is None:
        return read_top_cell(str(path))
    for cell in read_gds(str(path)):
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
_rust_add_port = Component.add_port
_rust_fill = Component.fill
_rust_to_dict = Component.to_dict


def _is_spec(value) -> bool:
    """Whether `value` is a name or gdsfactory9's dict spec, not an object, a
    factory or a stored kind-tagged reference."""
    return isinstance(value, str) or (isinstance(value, dict) and "kind" not in value)


def _component_add_port(
    self,
    name=None,
    x=None,
    y=None,
    angle=None,
    cross_section=None,
    *,
    port=None,
    center=None,
    width=None,
    orientation=None,
    layer=None,
    port_type=None,
    keep_mirror=None,
    mirror=None,
    domain=None,
    info=None,
):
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
    self,
    fill_cell,
    fill_layers=None,
    fill_regions=None,
    exclude_layers=None,
    exclude_regions=None,
    n_threads=None,
    tile_size=None,
    row_step=None,
    col_step=None,
    x_space=0.0,
    y_space=0.0,
    tile_border=None,
    multi=False,
):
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


def _component_to_dict(self, with_ports=False, *, exclude_none=True):
    """gdsfactory9's `Component.to_dict`: the component's `name`, `info` and
    `settings` as a plain dict, its ports when asked; `info` is cleaned for JSON
    (a float rounds to `serialization_max_digits`), as gdsfactory9's is."""
    from gdsfactory.serialization import clean_value_json

    data = _rust_to_dict(self, with_ports, exclude_none=exclude_none)
    data["info"] = clean_value_json(data["info"])
    return data


def _component_to_3d(self):
    """gdsfactory9's `Component.to_3d`: a `trimesh.Scene` of the layer stack."""
    from gdsfactory.export.to_3d import to_3d

    return to_3d(self)


Component.add_port = _component_add_port
Component.fill = _component_fill
Component.to_dict = _component_to_dict
Component.to_3d = _component_to_3d


class VirtualInstance:
    """A **virtual** instance: connectivity without geometry, gdsfactory9's `VInstance`. It is part of a circuit's netlist and
    placed nowhere.

    """

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"VirtualInstance({self.name!r})"


def _component_vinsts(self):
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


def _component_base(self):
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


def _component_plot(
    self, ax=None, return_fig=True, pixel_buffer_options=None, **kwargs
):
    """gdsfactory9's `Component.plot`: draw the component.

    Renders through `gdsfactory.plot` — the headless `gdsf-scene` renderer — and
    returns a rich `_Png` the notebook shows inline (so `c.plot()` works with
    no matplotlib), while `show=False`/`out=` give the compact bytes.
    gdsfactory9's `ax` and `return_fig` are accepted for compatibility but not
    carried, and a `pixel_buffer_options` `width`/`height` becomes `gdsfactory.plot`'s
    pixel size.
    """
    options = pixel_buffer_options or {}
    for key in ("width", "height"):
        if options.get(key) is not None:
            kwargs.setdefault(key, options[key])
    return plot(self, **kwargs)


Component.plot = _component_plot


def _component_repr_mimebundle(self, include=None, exclude=None):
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


def _component_get_netlist(self, recursive=False, *, component_names="fqn", **kwargs):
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
    self,
    *,
    target="gdsf",
    layer_stack=None,
    wait=False,
    connectivity=None,
    lyrdb=None,
    l2n=None,
    technology=None,
    keep_position=True,
    set_technology=True,
    file_format="gds",
):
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
