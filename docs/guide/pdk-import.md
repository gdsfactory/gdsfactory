# Importing a PDK

A foundry that does not ship a gdsfactory9 PDK usually ships what it has: a
**GDS or OASIS file** with the artwork, a table of layer numbers, and perhaps a
layer stack. gdsfactory10 can read that artwork directly and wrap it as a PDK, so you
keep using the foundry's own cells next to gdsfactory10's generic ones.

gdsfactory10 has no PDK registry to install into (see [PDKs](pdk.md)): a `Pdk` is an
ordinary value you build and query. Importing a PDK is therefore a recipe —
read the foundry's cells with `gf.read.import_gds` or `gf.read.import_oas`,
name their layers, and register the cells on a `Pdk`.

What survives the import depends on who wrote the file. A gdsfactory-style file
carries ports and settings in its metadata, and gdsfactory10 reads them back. Artwork
written by another tool has only geometry, so you add its ports yourself after
importing.

The blocks below run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.

## Reuse the generic layer map

A foundry layer is a `(layer, datatype)` pair with a name. gdsfactory10's generic PDK
already names the layers a silicon-photonics process shares, so reuse those
names where the foundry's numbers line up:

```gdsf
import gdsfactory as gf
from gdsfactory import gpdk

gpdk.LAYER.get_layer("WG"), gpdk.LAYER.get_layer_name((41, 0))
```

Most of a foundry's layers are its own, though. Build a `LayerMap` for the
process, taking the generic names for the layers it has in common and naming
the rest:

```gdsf
from gdsfactory.technology.layer_map import LayerMap

FAB = LayerMap(
    "fab1",
    WG=(1, 0),  # the tuple gdsfactory10's generic map calls WG
    WGCLAD=(2, 0),
    METAL=(41, 0),
    PORT=(1, 10),
    PAD=(10, 0),  # a layer the generic map does not name
)
FAB.get_layer("PAD"), FAB.get_layer_name((10, 0))
```

## A foundry library

A foundry GDS holds many cells. Build a small library here to stand in for one:
two cells on the process layers, named and cached with `@gf.cell`, written to
a single file.

```gdsf
@gf.cell
def fab_waveguide(length=10.0, width=0.5):
    c = gf.Component()
    c.add_polygon([(0, 0), (length, 0), (length, width), (0, width)], layer=FAB.WG)
    c.add_port("o1", center=(0, width / 2), width=width, orientation=180, layer=FAB.WG)
    c.add_port("o2", center=(length, width / 2), width=width, orientation=0, layer=FAB.WG)
    return c


library = gf.Component("fab_library")
library << fab_waveguide()
second = library << fab_waveguide(length=5.0)
second.movey(4)
library.write_gds("pdk.gds", no_empty_cells=True)
library
```

## Import a cell

`gf.read.import_gds` reads a layout file and returns a cell. With no
`cellname` it returns the top cell; pass one to pick a cell out of a
multi-cell file. The ports the file carries come back with it:

```gdsf
imported = gf.read.import_gds("pdk.gds", cellname=fab_waveguide().name)
imported.name, imported.ports, imported.layers()
```

Read every cell of the file at once with `import_gds_multiple_top_cells`, which
returns a `{name: cell}` mapping — the shape you iterate when wrapping a whole
library:

```gdsf
cells = gf.read.import_gds_multiple_top_cells("pdk.gds")
list(cells)
```

## OASIS

The same reader handles OASIS; `import_oas` is the named entry point for it (the
format is taken from the file's bytes, not its extension):

```gdsf
library.write_oas("pdk.oas")
oas_imported = gf.read.import_oas("pdk.oas", cellname=fab_waveguide().name)
oas_imported.name, oas_imported.ports
```

## Wrap imported cells as factories

An imported cell is a fixed piece of geometry. Wrap it in a `@gf.cell`
factory so it has a stable name, participates in caching, and can be registered
under a name on the PDK:

```gdsf
@gf.cell
def fab_waveguide_imported():
    return gf.read.import_gds("pdk.gds", cellname=fab_waveguide().name)
```

## Register the cells on a PDK

A `Pdk` bundles the layer map with the cells. Register the wrappers under the
names the process uses, and the PDK resolves both layers and cells:

```gdsf
from gdsfactory.pdk import Pdk

fab_pdk = Pdk(
    name="fab1",
    layers=FAB,
    cells={"fab_waveguide": fab_waveguide_imported},
)
fab_pdk.get_layer("PAD"), fab_pdk.get_component(fab_waveguide_imported).name
```

In a real package the wrappers are module-level functions, so
`get_component("fab_waveguide")` resolves the registered name. Here the wrapper
is a notebook local, so the PDK's `cells` mapping is the by-name path:

```gdsf
fab_pdk.cells["fab_waveguide"]().name
```

The PDK's cells are ordinary components, so they compose with gdsfactory10's own:

```gdsf
chip = gf.Component("chip")
first = chip << fab_pdk.get_component(fab_waveguide_imported)
second = chip << fab_pdk.cells["fab_waveguide"]()
second.movey(2)
chip
```

## Next

- [PDKs](pdk.md) — the generic PDK, its layer map, and building a `Pdk` value.
- [The layer stack](layer-stack.md) — thickness, z-position and material per
  layer, for device-level simulation.
- [Saving and loading](yaml-components.md) — the metadata a gdsfactory-style
  file carries alongside its geometry.
- [Migrating from gdsfactory9](../migration/index.md) — what each gdsfactory9
  name maps to in gf.
