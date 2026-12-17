---
description: >-
  One-page guide to moving code, PDKs and projects from gdsfactory9 to
  gdsfactory10: what stays the same, what changed on purpose, what is gone,
  and a checklist for a port.
---

# Migrating from gdsfactory9 to gdsfactory10

gdsfactory10 is a re-implementation of gdsfactory9 on a Rust core. It keeps
gdsfactory9's package tree, names and import paths as its compatibility target,
so most code runs unchanged. What changed is the model underneath: results live
in a content-addressed **store**, a PDK is a **value** rather than a global, and
there is no KLayout or kfactory. This page is the whole migration at a glance;
each section links to the page with the details.

!!! abstract "In one paragraph"
    Keep `import gdsfactory as gf`. Install the `gdsfactory` wheel (Python 3.12+).
    Run your code with `GdsfDivergenceWarning` turned into an error and fix
    what it reports. Stop relying on process-global state (`PDK.activate()`,
    `gf.CONF`, `gf.config.PATH`), on mutating cached components or their
    `settings`, and on anonymous or nested cells. Replace KLayout/kfactory types
    (`Region`, `kdb`, `Pin`, `LayerEnum`, `Schematic`, `ComponentReference`)
    with gdsfactory10's own. Expect netlists to list only recorded connections.

## What stays the same

- **The import.** `import gdsfactory as gf`, `gf.components`, `gf.Component`,
  `gf.Path`, `gf.CrossSection`, `gf.routing`, `gf.Pdk` and the submodule paths
  (`gdsfactory.components.…`, `gdsfactory.routing.…`) are where they were.
- **Writing cells.** A parametric cell is still a function decorated with
  `@gf.cell` that returns a `Component`. `<<`/`add_ref`, `connect`,
  `move`/`dmove`, `mirror`, `rotate`, ports, `write_gds`, `plot` and `show`
  all exist.
- **The library.** The generic PDK (`gf.gpdk`) and the built-in components are
  ported; almost all of them draw byte-identical GDS. The exceptions are
  listed in [per-cell divergences](divergences/cells.md).
- **Coverage is checked, not claimed.** Every gdsfactory9 name has a recorded
  disposition (fully ported, semi-ported, removed, …). The
  [mirror ledger](index.md) has the current counts, and the
  [name index](name-index.md) lists every name.

## Install

gdsfactory10 is not on PyPI yet. Build the wheel from this repository and
install it into the project's environment:

```sh
uv build --wheel                         # builds dist/gdsfactory-*.whl
uv pip install dist/gdsfactory-*.whl     # into your project's venv
```

- The distribution and the import are both still **`gdsfactory`**; the wheel
  replaces gdsfactory9 in place. Drop any gdsfactory9 pin (`gdsfactory~=9.x`)
  and remove `kfactory` and `klayout` from the project's dependencies.
- The wheel is `abi3`: one wheel serves CPython **3.12 or newer**. Older
  Pythons are not supported.
- Details: [Getting started](../guide/getting-started.md#installing-gdsfactory10).

## Migration checklist

1. **Swap the dependency** (above) and run the project's tests or build script.
2. **Make divergences loud.** gdsfactory10 never silently ignores a
   gdsfactory9 argument: an unsupported or renamed keyword warns with
   `GdsfDivergenceWarning`, and a removed name raises `MigrationError` (an
   `ImportError`) whose message names the replacement. Turn the warnings into
   errors while porting:

    ```python
    import warnings
    import gdsfactory as gf

    warnings.simplefilter("error", gf.GdsfDivergenceWarning)
    ```

    Or run pytest with `-W error::gdsfactory.GdsfDivergenceWarning`.
3. **Fix each report** with the tables in
   [partial ports](partial.md) (dropped or renamed arguments),
   [removed with an alternative](removed-with-alternatives.md) and
   [outright removed](removed.md).
4. **Remove global state:** `PDK.activate()`, `gf.CONF` reads, and
   `gf.config.PATH`/`GDSDIR_TEMP`/`home` (see [Globals](#globals-config-and-paths)).
5. **Lift nested cells** to module-level `@gf.cell` functions, and stop
   mutating components you got back from a cell call (see
   [Cells and the store](#cells-and-the-store)).
6. **Port the PDK:** give the `Pdk` a `prefix`, declare models with
   `@gf.model`, give cross-sections a `domain`, and replace `radius=` and
   `bbox_layers` (see [PDKs](#pdks)).
7. **Compare outputs.** Diff the GDS and netlists against gdsfactory9. Expect
   the documented differences in [Behaviour that changes output](#behaviour-that-changes-output)
   and nothing else. Any other difference is a bug worth reporting.
8. **Commit the Python, not the store.** Add `.gdsf/` to `.gitignore`.

## Cells and the store

gdsfactory9 caches cells in memory, per process. gdsfactory10 writes every
cell into the project's **store** (`.gdsf/`, an LMDB database). A cell is keyed
by its code and arguments, so the same call in a later run, or in another
process, is a lookup instead of a rebuild. The store is a derived cache: it is
rebuilt from the Python, so delete it freely and never commit it.

| gdsfactory9 habit | gdsfactory10 |
| --- | --- |
| Mutate a cached cell (`c.info["x"] = …`, move a child) and expect later callers to see it | Every call returns a **fresh copy**. Express the change in the cell's own body, or make a new call. [Details](divergences/copy-not-shared.md) |
| Write `c.settings[...]` | `settings` is **read-only**: it is the input that keyed the cell. Change a parameter by calling again. `info` is still writable. `settings` are written to GDS but not read back on import. [Details](divergences/frozen-settings.md) |
| Rename a cell (`c.name = "x"`) | A cell's name is derived from its factory and arguments and is read-only. `c.copy_anonymous()` returns a copy whose name you can set. [Details](../guide/cells.md#renaming) |
| Define `@gf.cell` helpers inside another cell, or return unnamed `gf.Component()`s | Every cell is a **named, module-level** factory (`module.function`). Lift nested helpers to module level. [Details](divergences/named-cells.md) |
| `gf.clear_cache()` to force a rebuild | Clears only the in-process caches. Change the code, or open a fresh store with `gf.open_store(path)`. |
| — | `with gf.build(): …` groups calls into one store write. |
| `ComponentReference` | `Instance` (what `<<`/`add_ref` return). |

Store paths, cell names and the build context: [Cells, naming and caching](../guide/cells.md),
[Configuration](../guide/config.md).

## Globals, config and paths

gdsfactory10 has no process-global configuration. Settings live with the
project (the nearest `pyproject.toml` above the file that starts the build) and
its store.

- **`gf.CONF`** is a compatibility namespace. It stores what you set and hands
  it back with a one-time warning per name, but gdsfactory10 never reads it.
  An unset name reads back as `None`, so `getattr(gf.CONF, "x", default)`
  returns `None`, not `default`. Move such settings into the PDK (a constant
  read with `pdk.get_constant`, a module constant, or a function parameter).
  [Details](divergences/conf-namespace.md)
- **`gf.config.PATH`**, `GDSDIR_TEMP`, `home`, `cwd`, `module_path`,
  `Config`, `logpath` and the plugin registry are removed and raise
  `MigrationError`. Use project-relative paths, and `gf.store_path()` /
  `gf.open_store()` for the store.
- **`PDK.activate()`** is a warning no-op, and there is no
  `get_active_pdk()` registry to switch (see [PDKs](#pdks)).

## PDKs

A gdsfactory9 PDK is activated into a global registry, and code resolves
layers, cross-sections and cells through whichever PDK is active. In
gdsfactory10 a `Pdk` is a **value** the project holds. Its `cells` and
`cross_sections` are views over the store, filtered by the PDK's `prefix`.

| gdsfactory9 | gdsfactory10 |
| --- | --- |
| `PDK.activate()` at import | Harmless warning; nothing to activate. Names resolve in the build's project. [Details](divergences/pdk-is-a-value.md) |
| `Pdk(name=…)` found by name | Spell the prefix: `Pdk(prefix="mypdk.tech", …)`. A cell is visible once its module is declared. |
| `get_component("name")` searches the active PDK | Resolves against the store's factories: a dotted name is fully qualified, a bare name must be unique among the project's factories (none or several is an error). Callables, `Component`s and dict specs still work. [Details](divergences/get-component-store.md) |
| `Pdk.models = {"name": fn}`, `sax_model_for`, `model_for` | Decorate every model with `@gf.model(engine=…, cells=[…])`. The scanner finds it in source; there is no `Pdk.models`. [Details](divergences/models-are-declarations.md) |
| `CrossSection(radius=…)` default bend radius | A cross-section has only `radius_min`. A bend has its own default `radius`, and routers choose theirs. `radius=` is dropped with a warning. [Details](divergences/min-bend-radius.md) |
| `bbox_layers` / `bbox_offsets` on a cross-section | Sections only. Use `gf.add_padding(layers=…, default=…)` or draw the slab as a second section. [Details](divergences/bbox-slab.md) |
| `port_names=` on a cross-section | `gf.path.extrude(ports=…)`. |
| Free-form `port_type` string; `Pdk.port_types`, `gf.port_type_of` | A cross-section has a `domain` (`optical`, `electrical`, `unspecified`) and its ports inherit it. `port.port_type` still reads; compare against `"unspecified"` too. `Pdk.port_types` is gone: read `cross_section.domain` or `port.domain`. [Details](divergences/port-domain.md) |
| `LayerEnum`, `Constants` | The layer map / `technology.Layer`, and `Pdk` constants (`pdk.get_constant`). |

Importing foundry GDS and wrapping it as cells: [Importing a PDK](../guide/pdk-import.md).
The PDK model in full: [PDKs](../guide/pdk.md).

## Cross-sections: read bands by role

In gdsfactory9, the first section traditionally defined the core. In
gdsfactory10, one or more bands can form the core. Pass their zero-based
indices as `core_bands` (default: `(0,)`). The first designated band in
**profile order** is the primary core. It supplies `xs.layer` and `xs.width`;
the width is not the combined span of all cores.

Instead of reading `xs.sections[0]` or `xs.bands()[0]`, use `xs.core`.
For example, a slot waveguide has two core rails and a cladding band:

```gdsf
import gdsfactory as gf

# Each band is ((layer, datatype), lower edge, upper edge) in microns.
left = ((1, 0), -0.25, -0.05)
right = ((1, 0), 0.05, 0.25)
cladding = ((72, 1), -2.0, 2.0)
xs = gf.CrossSection(
    "slot", [left, right, cladding], core_bands=(0, 1), domain="optical"
)

print(xs.core_bands)       # [0, 1] (indices)
print(xs.core)             # left
print(xs.cores)            # [left, right]
print(xs.auxiliary_bands)  # [cladding]
```

The same properties work on `port.cross_section`. Auxiliary bands include
all non-core bands, not just cladding: a heater can be auxiliary too.

**For backward compatibility, list the core bands first, primary core first.**
Some tools still assume the first section is the core. gdsfactory10 allows
cores anywhere: with `[cladding, left, right]`, use `core_bands=(1, 2)`.
The indices change, but `xs.core`, `xs.cores` and `xs.auxiliary_bands` return
the same bands.

### Request a width or specify the edges

Use `gf.cross_section.strip(width=...)`, `gf.rect` or a scalar port width
for a centred strip. The width snaps directly to the nearest **two project
DBU** (ties up), so both edges and the centre fit the grid. On a 1 nm
grid, 500.6 nm becomes 500 nm and 501 nm becomes 502 nm. Don’t round
to whole DBU first.

If you know the edges, give them directly. For example,
`gf.CrossSection("measured", [((1, 0), -0.250, 0.251)])` keeps its
501 nm span. Extrusion doesn't resize it. Pass `port.cross_section` to
reuse a physical aperture, especially after import. Passing `port.width`
instead requests a new centred width and loses any other bands.

## Netlists and schematics

- **Nets are recorded, not inferred.** `get_netlist` lists a net only for a
  connection the code made (`connect`, any router, `route_quad` included). Two
  ports that merely coincide are not a net, and a width-mismatched `connect`
  is one. [Details](divergences/recorded-nets.md)
- **Netlist defaults keep gdsfactory10's names and exact floats.** Pass
  `instance_namer=SmartNamer(function_namer)`, `component_namer=function_namer`
  and `serialization_max_digits=3` to reproduce gdsfactory9's output.
  [Details](divergences/netlist-defaults.md)
- **`Schematic`** (kfactory) is replaced by the circuit a component records:
  `component.get_circuit()`. [Netlists and schematics](../guide/schematic.md)
- **YAML.** `.pic.yml` files load through the Rust importer
  (`gf.read.from_yaml`). The Jinja/PyYAML template loaders, YAML-to-code and
  the uPDK importer are removed. [YAML components](../guide/yaml-components.md)

## Behaviour that changes output

These differences are deliberate and permanent. Port to them; do not work
around them.

- **Instance labels.** `@gf.cell` writes a text label on `LABEL_INSTANCE` for
  every reference given an explicit `name=`. gdsfactory9 labels only
  `from_yaml` instances. Leave `name=` unset if a cell must match gdsfactory9
  byte for byte. [Details](divergences/instance-labels.md)
- **Region offsets** (`offset`, `over_under`, `fix_width`) use a miter join.
  Orthogonal geometry is identical; a corner sharper than 60° can differ by a
  small area. A non-default `corner_mode` warns. [Details](divergences/region-joins.md)
- **`gf.show`** streams GDS to KLayout, not OASIS. Pass `file_format="oas"` for
  the old behaviour. [Details](divergences/show-format.md)
- **Individual cells** may differ by database-unit rounding slivers, labels or a
  deliberate model change. The full list, with the check that accepts each:
  [per-cell divergences](divergences/cells.md).

## What is gone

For examples covering units, regions, transforms and layer access, see
[Moving off KLayout and kfactory objects](layout-engines.md).

| Area | gdsfactory9 | Use instead |
| --- | --- | --- |
| KLayout | `Region`, engine-backed `kdb` objects, `KLayoutTechnology`, KLayout DRC/LVS runners, KLayout installers | Region operations on `Component` (`gf.boolean`, `offset`, `over_under`). Run DRC/LVS in KLayout itself. |
| kfactory types | `Pin`/`DPin`/`Pins`, `Symmetric`/`AsymmetricCrossSection`, `LayerEnum`, `Constants`, `Schematic`, `kcell_to_component` | `Port`, `CrossSection`, the layer map, `Pdk`, `get_circuit()`; `import_gds` returns gdsfactory10 components |
| CLI and tooling | `gdsfactory.cli` (`gf watch`, `gf show`, …), the file watcher, the git diff driver | The separate `gdsf` command line and app, which watch the project themselves |
| Global state | `CONF` (as a real config), `PATH`, `Config`, temp/home/log paths, plugins | Project, store and `Pdk` (see [Globals](#globals-config-and-paths)) |
| Python YAML stack | YAML representers, `cell_from_yaml_template`, `from_yaml_to_code`, `from_updk` | `gf.read.from_yaml` for `.pic.yml` |
| Routing helper types | `LoopPosition`, `LoopSide`, `PathLengthConfig` | Explicit router arguments |

The complete lists, generated from the ledger:
[removed with an alternative](removed-with-alternatives.md) and
[outright removed](removed.md).

## Arguments that changed

A **semi-ported** function works, but some gdsfactory9 keywords are dropped or
renamed. No function takes a `**kwargs` pass-through: a keyword it does not
accept warns and is dropped, never silently.

- `GdsfDivergenceWarning: 'f' got 'a'; try 'b' instead` means the argument was
  renamed. Pass `b`.
- `GdsfDivergenceWarning: 'f' got 'a'; not implemented by gdsfactory10 yet`
  means the argument is a known gap and was dropped.

The dropped arguments cluster in the routers (`route_bundle`, `route_single`),
the port selectors, `import_gds`, `get_netlist`, `pack`, `extrude` and the
grid. Common renames: the booleans take `component1`/`component2` instead of
`region1`/`region2`, and cross-section factories move `port_names` to
`gf.path.extrude(ports=)` and `bbox_*` to `gf.add_padding`. The full table is
[partial ports](partial.md).

## Look up a single name

- [Name index](name-index.md): every gdsfactory9 name with its disposition
  and note. The site search (`/`) indexes it too.
- [API reference](../api/index.md): gdsfactory10 signatures, with runnable
  examples.
- [Divergences](divergences/index.md): every deliberate behaviour difference,
  each with gdsfactory9's behaviour, gdsfactory10's, the reason and the porting
  impact.
