# Core (`cell`, `show`, `xsection`)

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

6 mirrored callable(s) · 6 with runnable examples.

## `gdsfactory._cell.cell`

```python
def cell(_func: Callable[..., Component] | None = None, /, *, check_ports: bool = True, symbol: Annotated[str | None, MirrorAdded] = None, schematic: Annotated[str | os.PathLike[str] | None, MirrorAdded] = None, check_instances: str | bool | None = None, basename: str | None = None, register_factory: bool = True, post_process: Iterable[Callable[[Component], None]] | None = None, tags: Sequence[str] | None = (), ports: dict[str, list[str]] | None = None) -> Callable[..., Component] | Callable[[Callable[..., Component]], Callable[..., Component]]
```

*Source: [`python/gdsfactory/_cell.py:171`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/_cell.py#L171)*

Declare a parametric cell.

Use `@gdsfactory.cell` or `@gdsfactory.cell(symbol="mmi1x2")`. `symbol` names an SVG in
the embedded symbol library (for example `straight`, `bend`, `mmi1x2`); the
schematic editor draws it and anchors the realized ports to its stubs.

`schematic` is the path to the hand-authored schematic circuit file this
cell realizes: the projected circuit then points back at
it, and an annotated layout view compares the realized layout against it.
`check_instances` (gdsfactory/kfactory's instance checker) is accepted for
compatibility and ignored: gdsfactory10's store owns resolution.

`tags` are descriptive labels recorded with the definition (gdsfactory9's
`tags`); `gdsfactory.factories_by_tag` selects the cells that carry one. Tags are
presentation metadata, never part of the content key, so changing them does
not rebuild a cell. `tags=None` is accepted as no tags.

`check_ports` (default `True`) raises `ValueError` when the returned
component has two ports of one name. `post_process` functions are called
in order on the returned component before the store stages it, so they
are part of the stored artifact; the decorator's arguments are in the
module's fingerprint, so changing them rebuilds the cell. `ports` (a
gdsfactory9 `PortsDefinition`, ports named by side `right`, `top`, `left`,
`bottom`) is checked against the returned ports as gdsfactory9 does.
`register_factory=False` declares the cell when it is first called, not
when its module is imported.

`snap_ports` (gdsfactory10 keeps exact port centres and snaps them when GDS is
written) and `add_port_layers` (gdsfactory10 has no netlist layer mapping) are
accepted and dropped by the `@mirrors` wrapper with a
`GdsfDivergenceWarning`, as are the kfactory mechanics gdsfactory10's store subsumes (`cache`, `drop_params`,
`overwrite_existing`, `layout_cache`, `debug_names`, `set_name`,
`set_settings`, `with_module_name`) and the arguments gdsfactory10 records
elsewhere (`info`, `lvs_equivalent_ports`, `schematic_function`).

Args:
    _func:  func.
    check_ports: Raise on duplicate port names.
    symbol: [adds] Symbol.
    schematic: [adds] Schematic.
    check_instances: Check instances.
    basename: Basename.
    register_factory: Declare the cell at import (`True`) or at its first call.
    post_process: Functions called on the component before it is stored.
    tags: Tags; `None` is no tags.
    ports: Port names by side, checked against the returned ports.

gdsfactory9 Args:
    add_port_layers: [removed] gdsfactory10 has no netlist layer mapping; draw port markers with `add_pins` / `create_pin`.
    cache: [removed] the store is the cache.
    debug_names: [removed] gdsfactory10 names a cell <module>.<leaf>, not by its parameters.
    drop_params: [removed] gdsfactory10 keys an artifact by every declared parameter; dropping one would collapse distinct calls onto one artifact.
    info: [removed] set `component.info` in the cell body; gdsfactory10 keeps one place for a cell's info.
    layout_cache: [removed] the store is the cache.
    lvs_equivalent_ports: [removed] gdsfactory10 has no factory registry (kfactory's `kcl.factories`) to record it on.
    overwrite_existing: [removed] the store is the cache.
    schematic_function: [removed] gdsfactory10's schematic is a circuit file (`schematic=`), not a function.
    set_name: [removed] the store names a cell from its artifact; an unnamed cell has no gdsfactory10 meaning.
    set_settings: [removed] the store records every call's parameters as the component's settings.
    snap_ports: [removed] gdsfactory10 keeps exact port centres; snapping happens when GDS is written.
    with_module_name: [removed] gdsfactory10 already qualifies a cell name with its module.

Returns:
    Result of type `Callable[..., Component] | Callable[[Callable[..., Component]], Callable[..., Component]]`.

!!! note "Argument dispositions"
    - **Removed:** `add_port_layers` (gdsfactory10 has no netlist layer mapping; draw port markers with `add_pins` / `create_pin`); `cache` (the store is the cache); `debug_names` (gdsfactory10 names a cell <module>.<leaf>, not by its parameters); `drop_params` (gdsfactory10 keys an artifact by every declared parameter; dropping one would collapse distinct calls onto one artifact); `info` (set `component.info` in the cell body; gdsfactory10 keeps one place for a cell's info); `layout_cache` (the store is the cache); `lvs_equivalent_ports` (gdsfactory10 has no factory registry (kfactory's `kcl.factories`) to record it on); `overwrite_existing` (the store is the cache); `schematic_function` (gdsfactory10's schematic is a circuit file (`schematic=`), not a function); `set_name` (the store names a cell from its artifact; an unnamed cell has no gdsfactory10 meaning); `set_settings` (the store records every call's parameters as the component's settings); `snap_ports` (gdsfactory10 keeps exact port centres; snapping happens when GDS is written); `with_module_name` (gdsfactory10 already qualifies a cell name with its module)
    - **gdsfactory10 additions:** `schematic`, `symbol`

```gdsf
import gdsfactory as gf

@gf.cell
def rect_cell(width: float = 5.0, height: float = 2.0) -> gf.Component:
    c = gf.Component()
    c.add_polygon([(0, 0), (width, 0), (width, height), (0, height)], layer=(1, 0))
    return c

c = rect_cell(width=8.0)
c.plot()
```

## `gdsfactory._deprecation.deprecate`

```python
def deprecate(old_name: str, new_name: str | None = None, stacklevel: int = 3) -> None
```

*Source: [`python/gdsfactory/_deprecation.py:12`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/_deprecation.py#L12)*

Warn that `old_name` is deprecated, as gdsfactory9's.

Args:
    old_name: Old name.
    new_name: New name.
    stacklevel: Stacklevel.

Returns:
    None.

```gdsf
import warnings
from gdsfactory._deprecation import deprecate

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    deprecate("old_fn", new_name="new_fn")
    print(caught[0].message)
```

## `gdsfactory._kcl.clear_cache`

```python
def clear_cache(kcl: Annotated[_gdsf.KCLayout | _gdsf.Session | None, MirrorTypeDivergence('gdsfactory10 has no kfactory KCLayout')] = None) -> None
```

*Source: [`python/gdsfactory/_kcl.py:67`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/_kcl.py#L67)*

Drop gdsfactory10's in-process caches, as gdsfactory9's `clear_cache`.

Re-modeled: gdsfactory10 has no layout to clear, so it drops the Rust fingerprint
cache; the `kcl` argument is accepted for compatibility.

Args:
    kcl: [type_divergence: gdsfactory10 has no kfactory KCLayout] Legacy kfactory KCLayout parameter (unused in gdsfactory10).

Returns:
    None.

!!! note "Argument dispositions"
    - **Type divergence (review):** `kcl` (gdsfactory10 has no kfactory KCLayout)

```gdsf
import gdsfactory as gf

gf.clear_cache()
```

## `gdsfactory._kcl.temporary_kcl`

```python
def temporary_kcl(name: str) -> Annotated[Iterator[_gdsf.Session], MirrorTypeDivergence("gdsfactory10 yields a lightweight stub context instead of gdsfactory9's Iterator[kf.KCLayout]")]
```

*Source: [`python/gdsfactory/_kcl.py:19`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/_kcl.py#L19)*

Yield a temporary store `Session` and remove it on every exit path.

Re-modeled: gdsfactory9 yields a kfactory `KCLayout`; gdsfactory10 has no layout
cache, so it yields a `Session` on a temporary store.

Args:
    name: Optional component or cell name.

Yields:
    [type_divergence: gdsfactory10 yields a lightweight stub context instead of gdsfactory9's Iterator[kf.KCLayout]] Yielded `Iterator[Session]` context.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 yields a lightweight stub context instead of gdsfactory9's Iterator[kf.KCLayout])

```gdsf
from gdsfactory._kcl import temporary_kcl

with temporary_kcl("scratch") as session:
    print(type(session).__name__)
```

## `gdsfactory.cross_section.utils.xsection`

```python
def xsection(func: Callable[..., CrossSection] | None = None, *, name: Annotated[str | None, MirrorAdded] = None) -> _ProfileFactory | Callable[[Callable[..., CrossSection]], _ProfileFactory]
```

*Source: [`python/gdsfactory/_xsection.py:71`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/_xsection.py#L71)*

Declare a cross-section factory.

Use `@gdsfactory.xsection` on a function that returns a `gdsfactory.CrossSection`.
The function may take parameters (for example `width`), so a component can
reuse a named profile at the width it needs:

    import gdsfactory as gf

    @gf.xsection
    def strip(width=0.5):
        return gf.CrossSection("strip", [((1, 0), -width / 2, width / 2)])

    gf.extrude(component, strip(width=0.3), points)

The factory is a **definition** and a call returns a profile **realization**
of it at the call's parameters. The decorator registers the
factory's schema and its default profile at import; each call records its
own profile, so every width used is in the store.

Args:
    func: Func.
    name: [adds] Optional component or cell name.

gdsfactory9 Args:
    xs_container: [removed] the store is the registry, not an in-process dict.

Returns:
    Result of type `Callable[..., CrossSection]`.

!!! note "Argument dispositions"
    - **Removed:** `xs_container` (the store is the registry, not an in-process dict); `xs_default_mapping` (the store is the registry, not an in-process dict)
    - **gdsfactory10 additions:** `name`

```gdsf
import gdsfactory as gf

import gdsfactory as gf

@gf.xsection
def custom_strip(width: float = 0.5):
    return gf.CrossSection("custom_strip", [((1, 0), -width / 2, width / 2)], domain="optical")

xs = custom_strip(width=0.6)
c = gf.components.straight(length=10, cross_section=xs)
c.plot()
```

## `gdsfactory.show`

```python
def show(component: _gdsf.Component | str | os.PathLike[str], *, target: Annotated[Literal['gdsf', 'klayout', 'matplotlib'], MirrorAdded] = 'gdsf', layer_stack: Annotated[str | os.PathLike[str] | None, MirrorAdded] = None, wait: Annotated[bool, MirrorAdded] = False, connectivity: Annotated[bool | None, MirrorAdded] = None, lyrdb: Annotated[str | os.PathLike | None, MirrorTypeDivergence('a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save')] = None, l2n: Annotated[str | os.PathLike | None, MirrorTypeDivergence('a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save')] = None, technology: str | None = None, keep_position: bool = True, set_technology: bool = True, file_format: Annotated[Literal['gds', 'oas'], MirrorTypeDivergence("default 'gds', a deliberate divergence: gdsfactory10's GDS writer is its reference stream; gdsfactory9 defaults to 'oas', still available as file_format='oas'")] = 'gds') -> str | bytes
```

*Source: [`python/gdsfactory/_show.py:36`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/_show.py#L36)*

Show a component (or a `.gds` path).

`target` picks where. `"gdsf"` (the default) shows a store-backed component
in a running host application on the same store when one answers,
and otherwise opens the standalone `gdsf-viewer` on a temporary layout;
`"klayout"` streams to KLayout through `gdsfactory.klayout_sync`; `"matplotlib"`
renders the layout and shows it in a matplotlib window, importing
matplotlib only then (it is never a gdsfactory10 dependency).

`layer_stack` is a path to a layer-stack JSON for the viewer and
matplotlib; `wait=True` blocks until the standalone viewer exits;
`connectivity=None` inherits the active PDK's rules for the standalone
viewer (supply two-layer direct or three-layer via rules to override them,
or `{}` for same-layer tracing only, or an explicit `symbols`/`rules`
mapping). The KLayout options apply to the `"klayout"` target only and
warn with a `GdsfDivergenceWarning` elsewhere: `lyrdb` and `l2n` open a
report or netlist database file with the layout, `technology` (sent when
`set_technology`) picks the KLayout technology, `keep_position` keeps
KLayout's current view, and `file_format` is the format of the streamed
file. A `.gds` path always opens in the standalone viewer. Returns the
layout path, or the store cell name when a host application showed it.

Args:
    component: Component to operate on.
    target: [adds] Target.
    layer_stack: [adds] Layer stack.
    wait: [adds] Wait.
    connectivity: [adds] Connectivity.
    lyrdb: [type_divergence: a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save] A KLayout report database file (.lyrdb/.rdb) to show with the layout.
    l2n: [type_divergence: a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save] A KLayout netlist database file (.l2n) to show with the layout.
    technology: KLayout technology name to show the layout with.
    keep_position: Keep the current KLayout position if a view is already open.
    set_technology: Send `technology` to KLayout.
    file_format: [type_divergence: default 'gds', a deliberate divergence: gdsfactory10's GDS writer is its reference stream; gdsfactory9 defaults to 'oas', still available as file_format='oas'] Format of the streamed file, `"gds"` or `"oas"`.

gdsfactory9 Args:
    layout: [alternative -> component] Use `component` instead.
    library_save_options: [removed] a kdb.SaveLayoutOptions; gdsfactory10 writes the layout with its own writer, which takes no KLayout options.
    markers: [removed] KLayout marker shapes and lay.Marker configs; gdsfactory10 has no kdb shapes or KLayout session to draw them in.
    save_options: [removed] a kdb.SaveLayoutOptions; gdsfactory10 writes the layout with its own writer, which takes no KLayout options.
    use_libraries: [removed] saves other KCLayouts as KLayout libraries; gdsfactory10 has no KCLayout registry, so every placed cell is written into the one file.

Returns:
    The displayed cell name or layout path, or PNG bytes for matplotlib.

!!! note "Argument dispositions"
    - **Alternative:** `layout` → `component`
    - **Removed:** `library_save_options` (a kdb.SaveLayoutOptions; gdsfactory10 writes the layout with its own writer, which takes no KLayout options); `markers` (KLayout marker shapes and lay.Marker configs; gdsfactory10 has no kdb shapes or KLayout session to draw them in); `save_options` (a kdb.SaveLayoutOptions; gdsfactory10 writes the layout with its own writer, which takes no KLayout options); `use_libraries` (saves other KCLayouts as KLayout libraries; gdsfactory10 has no KCLayout registry, so every placed cell is written into the one file)
    - **Type divergence (review):** `file_format` (default 'gds', a deliberate divergence: gdsfactory10's GDS writer is its reference stream; gdsfactory9 defaults to 'oas', still available as file_format='oas'); `l2n` (a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save); `lyrdb` (a path only: gdsfactory10 has no KLayout ReportDatabase/LayoutToNetlist object to save)
    - **gdsfactory10 additions:** `connectivity`, `layer_stack`, `target`, `wait`

```gdsf
import gdsfactory as gf

c = gf.components.straight(length=10)
# gf.show(c) opens the desktop viewer; in headless/browser docs use plot():
gf.plot(c)
```
