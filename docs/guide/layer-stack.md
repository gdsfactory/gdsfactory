# Layer stack

A GDS file is flat: a layer is just a `(layer, datatype)` pair and every shape
on it lies in the same plane. A real chip is not flat. A **layer stack** gives
each layer a vertical position, a thickness and a material, so the same
polygons can be read as a 3D structure — for a cross-section, a mesh, or a
device simulation.

In gdsfactory10 the stack is an ordinary value. `LayerStack` is a Rust-backed type, and a stack is a mapping of names to `LayerLevel`s. You read
it, filter it, build one of your own, and hand it to whatever extrudes it.
`gf.gpdk.LAYER_STACK` is the generic stack — the process the rest of this
guide draws on.

Every level names a layer plus its `thickness` (microns), its `zmin` (where it
starts in the stack), its `material`, and a handful of simulation hints
(`mesh_order`, `sidewall_angle`). A level's layer is either a plain
`LogicalLayer` or a **derived** layer: a boolean expression such as
`WG − DEEP_ETCH − SHALLOW_ETCH` for the fully-etched core.

The blocks below run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## The stack is a value

Read the generic stack: its type, how many levels it carries, and their names.

```gdsf
import gdsfactory as gf
from gdsfactory.gpdk import LAYER_STACK
from gdsfactory.technology import LayerStack, LayerLevel, LogicalLayer

type(LAYER_STACK).__name__, len(LAYER_STACK), list(LAYER_STACK.layers.keys())
```

`layers` is a **live** mapping keyed by level name. Look one level up — a
`LayerLevel` reports its own thickness, z-position and material:

```gdsf
core = LAYER_STACK.layers["core"]
core.material, core.thickness, core.zmin
```

## Levels and their heights

Each level spans from `zmin` to `zmin + thickness`. Walking the stack gives a
name, a material and the vertical extent of every level (`undercut` is negative
— it is a void carved out of the box):

```gdsf
for name, level in LAYER_STACK.layers.items():
    print(f"{name:12} {level.material:9} zmin={level.zmin} thickness={level.thickness}")
```

The heights are the whole point: a `metal3` level is 2 µm thick and starts at
z = 3.2, so it reaches 5.2 µm, while the silicon core is 0.22 µm at z = 0:

```gdsf
extent = {
    name: (level.zmin, level.zmin + level.thickness)
    for name, level in LAYER_STACK.layers.items()
}
extent["core"], extent["metal3"]
```

## Derived layers

A level does not have to be a single layer. The core is what is left of `WG`
after the deep and shallow etches are removed, and `derived_layer` names the
layer an extruder should read for it:

```gdsf
type(core.layer).__name__, core.derived_layer
```

You build such expressions yourself with the normal operators. `LogicalLayer`s
subtract with `-`, intersect with `&`, and union with `|`:

```gdsf
LogicalLayer(layer="SHALLOW_ETCH") & LogicalLayer(layer="WG")
```

## Filtering and modifying

Reading is not enough; a stack is a value you shape. `filter` returns a copy
with only the named levels:

```gdsf
metal = LAYER_STACK.filter(["metal1", "metal2", "metal3"])
list(metal.layers.keys())
```

`model_copy` is a deep copy, so changing a level on the copy leaves the original
alone. Assigning into `layers` replaces a level:

```gdsf
thicker = LAYER_STACK.model_copy()
level = thicker.layers["core"]
thicker.layers["core"] = LayerLevel(layer=level.layer, thickness=0.9, zmin=0.0, material="si")
thicker.layers["core"].thickness, LAYER_STACK.layers["core"].thickness
```

## A stack of your own

A `LayerStack` is built from a dict of `LayerLevel`s. Nothing global changes:
it is just an object you hold. `to_source` renders it back as the
`LayerStack(...)` call that would recreate it — the same form the project's own
technology declaration is written in:

```gdsf
stack = LayerStack(layers={
    "core": LayerLevel(layer=LogicalLayer(layer="WG"), thickness=0.22, zmin=0.0, material="si"),
    "clad": LayerLevel(layer=LogicalLayer(layer="WAFER"), thickness=3.0, zmin=0.0, material="sio2"),
})
print(stack.to_source())
```

## How the stack feeds extrusion

Extrusion is the stack applied to geometry: every polygon on a level's layer
becomes a prism between `zmin` and `zmin + thickness`. Here a straight
waveguide's polygon on `WG` is lifted to the core level's vertical extent:

```gdsf
import numpy as np

c = gf.components.straight(length=8, width=0.5)
polygon = np.asarray(c.get_polygons(layer=(1, 0))[0], dtype=float)
bottom = np.column_stack([polygon, np.full(len(polygon), core.zmin)])
top = np.column_stack([polygon, np.full(len(polygon), core.zmin + core.thickness)])
bottom[0], top[0]
```

The same information feeds the exporters. `gf.export.to_stl` writes each
level's polygons as an extruded ASCII STL, using only numpy — the z values in
the file come straight from the level's `zmin` and `thickness`:

```gdsf
from gdsfactory.export.to_stl import to_stl

to_stl(gf.components.rectangle(size=(4, 2), layer=(41, 0)), "rect.stl", layer_stack=LAYER_STACK)
print(open("rect_41_0.stl").read().splitlines()[0])
```

`to_3d` does the same and returns a `trimesh.Scene`, filling a level marked
`background=True` across the whole bounding box. It needs `trimesh`, which the
browser runtime does not bundle, so this page builds the prism directly.

## The generic stack from the wafer up

`gf.gpdk.LAYER_STACK` is not written by hand: `WAFER_STACK` is the bare
substrate the process starts from, and `get_process()` is the ordered list of
etch, implant, grow and planarize steps that produce the final stack.

```gdsf
from gdsfactory.gpdk.layer_stack import WAFER_STACK, get_process

list(WAFER_STACK.layers.keys()), len(get_process())
```

## Next

- [PDKs](pdk.md) — the layer map, cross-sections and the stack as a PDK value.
- [Component basics](geometry.md) — the polygons and layers a stack extrudes.
- [On a grid](grid.md) — snapping geometry when you build it.
- [The migration guide](../migration/index.md) — what each gdsfactory9 name maps
  to in gf.
