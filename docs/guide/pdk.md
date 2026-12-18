# PDKs

A process design kit (PDK) is a Python package. It contains **data** describing
the fabrication process and **factories** that draw devices, define cross-sections
or model their behaviour. Only the data belongs in a `Technology`.

## The generic PDK

```gdsf
import gdsfactory as gf

generic = gf.gpdk.TECH
generic.get_layer("WG"), generic.dbu, generic.get_constant("wavelength")
```

## Layers

Put a module-level `TECH` binding in your package's `tech.py`. The expression
can call any Python code. A layer map by itself does not select a process.

```gdsf
from gdsfactory.technology import LayerMap


class LAYER(LayerMap):
    WG = (31, 0)
    SLAB = (32, 0)


blue = gf.Technology(layers=LAYER, dbu=0.0005, constants={"gap": 0.2})
blue.get_layer("WG"), blue.get_constant("gap")
```

The database unit is in micrometres; the default is 0.001 (1 nm).
A technology is immutable. Derive another with `blue.copy(dbu=0.001)`.
A display name is optional; it is not a lookup key.

## The layer stack

The layer map defines names. The stack describes heights and materials;
views describe how to draw the layers. Pass these as `layer_stack`,
`materials` and `layer_views` when constructing the technology.

```gdsf
list(generic.layer_stack.to_dict())[:4]
```

## Choosing a technology

For a package called `fab.blue`, put `TECH = gf.Technology(...)` in
`fab/blue/tech.py`. If that file does not bind `TECH`, discovery checks
the package's other immediate modules, including `__init__.py`. A nested
package can declare another process. The nearest enclosing declaration wins.

To share a process, re-export it in the consuming package:

```python
from fab.blue.tech import TECH as TECH
```

This preserves the original owner. To create a new owner instead:

```python
from fab.blue.tech import TECH as BASE

TECH = BASE.copy(dbu=0.001)
```

Without a declaration the outer factory inherits from its reachable imports,
including indirect imports through a component library. Unused siblings and
merely installed kits do not vote. Two distinct reachable owners are an error:
re-export one, or pass it explicitly. Discovery reads source without running
candidate packages. Errors evaluating the selected declaration propagate.
Only a neutral design uses the generic process by default.

## Cells

A build selects once, before drawing or looking in the cache. Its children
use the same process, even when their own package declares another one.
In notebooks, pass the technology directly:

```gdsf
with gf.build(tech=blue):
    block = gf.c.rectangle(size=(2, 3), layer="WG")
block.layers, block.kcl.dbu, block.area("WG")
```

A standalone `gf.Component(tech=blue)` also keeps its grid and layer map.
Rebuild children on the destination grid rather than placing incompatible
integer coordinates. Re-hosting resolves symbolic names; it does not translate
explicit layer pairs. Missing names are errors.

## Cross-sections

Use factories directly or resolve them with `gf.get_cross_section` and
`gf.get_component`. These lookups are separate from process data.

```gdsf
xs = gf.get_cross_section("strip", width=0.6)
gf.get_component(gf.c.straight, length=5, cross_section=xs).dxsize
```

## Next

- [Importing a PDK](pdk-import.md)
- [Configuration](config.md)
