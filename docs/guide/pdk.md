# PDKs

A **process design kit** (PDK) collects the facts a foundry fixes for a process:
the layer map, the cross-section profiles, the layer stack, and the cells built
for that process. In gdsfactory9 a PDK is a process-wide singleton that you
`activate()`, and afterwards `get_layer`, `get_component` and
`get_cross_section` resolve names *through* it.

gdsfactory10 has **no active PDK**. A `Pdk` is an ordinary value — a dataclass — that
you query with its own `get_layer`, `get_cross_section` and `get_component`
methods. There is nothing to switch on: a bare `gf.get_component` resolves in
the current project's context, never through an activated PDK. The project owns the PDK and the store is the project.
`Pdk.activate()` survives for gdsfactory9 compatibility but only warns that it
does nothing.

`gf.gpdk.PDK` is the generic PDK — gdsfactory10's own layer map, layer stack and
cross-section presets — ready to read. This page reads it, builds a PDK of your
own, and resolves layers, cross-sections and cells by name.

The blocks below run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## The generic PDK

`gf.gpdk.PDK` is a full `Pdk` value. Read its name, its registered
cross-section profiles and its constants:

```gdsf
import gdsfactory as gf
from gdsfactory import gpdk

pdk = gpdk.PDK
pdk.name, list(pdk.cross_sections)[:5], pdk.get_constant("wavelength")
```

## Layers

A layer is a `(layer, datatype)` pair. The PDK's `layers` is a `LayerMap` — a
name to pair mapping you can look up in both directions:

```gdsf
layers = gpdk.LAYER
layers.get_layer("WG"), layers.get_layer((41, 0)), layers.get_layer_name((49, 0))
```

Define your own map for a process by naming its layers. gdsfactory10's `LayerMap` is a
Rust-backed value, so it is built from keyword arguments rather than
subclassed:

```gdsf
from gdsfactory.technology.layer_map import LayerMap

FAB = LayerMap("fab1", WG=(1, 0), M1=(41, 0), M2=(45, 0))
FAB.get_layer("M1"), FAB.names()
```

## The layer stack

The layer stack gives each layer a thickness, a z-position and a material, for
device-level simulation. `gf.gpdk.LAYER_STACK` is the generic stack; its
`to_dict()` lists the named levels, each with its material and thickness in
microns:

```gdsf
stack = gpdk.LAYER_STACK.to_dict()
list(stack)
```

```gdsf
stack["core"]["material"], stack["core"]["thickness"]
```

## A PDK is a value

A `Pdk` bundles a layer map with cross-sections, cells and settings. Building
one changes nothing global — it is just an object you hold and query:

```gdsf
from gdsfactory.pdk import Pdk

fab = Pdk(name="fab1", layers=FAB)
fab.name, fab.get_layer("WG"), fab.get_layer_tuple("M2")
```

## Cross-sections

A cross-section profile is a factory too. `@xsection` names it, and
`cross_section()` builds the profile from a width and a layer:

```gdsf
from gdsfactory.cross_section import cross_section, xsection


@xsection
def my_rib(width=0.5, layer=(1, 0), radius=10.0):
    return cross_section(width=width, layer=layer, radius=radius)
```

The profile is declared against the PDK: `get_cross_section` resolves it by
name, and a keyword customizes it at the call rather than redefining it:

```gdsf
fab.get_cross_section("my_rib").width, fab.get_cross_section("my_rib", width=2.0).width
```

A profile name works anywhere a cross-section is accepted, so a component
built for the process needs only the name:

```gdsf
c = gf.components.straight(cross_section="my_rib")
c.plot()
```

## Cells

Cells are parametric functions that return components. Decorate one with
`@gf.cell` so it is named and cached, and draw on the PDK's layer:

```gdsf
@gf.cell
def fab_waveguide(length=10.0, width=0.5):
    c = gf.Component()
    c.add_polygon([(0, 0), (length, 0), (length, width), (0, width)], layer=FAB.WG)
    return c
```

Register it under a name on the PDK and the PDK answers that name:

```gdsf
fab = Pdk(name="fab1", layers=FAB, cells={"fab_waveguide": fab_waveguide})
fab.cells["fab_waveguide"](length=20).name
```

`get_component` builds a **component spec**, which may be the factory itself, a
registered name, or a dict with the name under `component` and its settings
nested under `settings`:

```gdsf
(
    fab.get_component(fab_waveguide, length=20).name,
    fab.get_component("mmi1x2").name,
    fab.get_component(dict(component="mmi1x2", settings=dict(length_mmi=10.0))).name,
)
```

## `activate()` does nothing

gdsfactory9's PDK is a global singleton, so code calls `PDK.activate()` to make
it current. gdsfactory10 has nothing to activate: the project is already the context a
build resolves in, so `Pdk.activate()` only warns. You may see that warning in
gdsfactory-derived code; it is expected, and the call is harmless:

```gdsf
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    fab.activate()
str(caught[0].message)
```

## `get_active_pdk`

`gf.get_active_pdk()` returns the **context's** PDK view, not a registry you
can switch. It is the project's prefix, layer map and declarations, and it
answers a name the way a build would:

```gdsf
gf.get_active_pdk().name, gf.get_active_pdk().get_layer("WG")
```

Because there is no registry, `get_active_pdk` accepts only the generic PDK —
any other name is refused rather than activated:

```gdsf
try:
    gf.get_active_pdk("some_fab")
except ValueError as error:
    str(error)
```

## Next

- [Component basics](geometry.md) — polygons, references, ports and booleans.
- [Cells, naming and caching](cells.md) — how `@cell` turns a recipe into a
  store entry.
- [Paths and cross-sections](paths.md) — how a profile extrudes into geometry.
