# Components from YAML

A `Component` can be built from Python, but it can also be **described** by a
netlist in YAML: a human-readable document that lists the cells you place
(instances), where each one goes (placements), how they connect (connections)
and how to route between them (routes). gdsfactory10 reads that document and returns the
same kind of `Component` a `@cell` factory would build.

The format is gdsfactory10's `.pic.yml` dialect and the importer is
`gf.read.from_yaml`. It lowers the YAML inside the Rust extension (which parses
it with `serde_yaml`) and composes the result from the project's store, so every
instance names a cell gdsfactory10 already knows how to build. The importer also accepts
a mapping you parsed yourself, and a path to a `.pic.yml` file.

This page is also a check that **PyYAML** works in the docs runtime: the first
block imports `yaml` directly and parses a netlist with it, exactly as a script
would. The blocks share one namespace and run top to bottom.

## The netlist is ordinary YAML

gdsfactory10 depends on PyYAML, so a netlist is a plain YAML document you can parse,
inspect and edit with the standard library.

```gdsf
import gdsfactory as gf
import yaml

print("PyYAML", yaml.__version__)
```

A netlist is a mapping of sections. Parse one with `yaml.safe_load` and look at
what the importer sees:

```gdsf
netlist = """
name: mmis
instances:
  mmi_long:
    component: mmi1x2
    settings:
      width_mmi: 4.5
      length_mmi: 10
placements:
  mmi_long:
    x: 20
    y: 10
"""

document = yaml.safe_load(netlist)
document["instances"]
```

## Build a component

Pass the text — or the mapping PyYAML already parsed — to
`gf.read.from_yaml`. Each `component` names a cell in the library, and its
`settings` are that cell's arguments.

```gdsf
c = gf.read.from_yaml(netlist)
c.plot()
```

```gdsf
gf.read.from_yaml(document).name
```

The importer also takes a path, in the spirit of the `.pic.yml` files a project
carries:

```gdsf
import pathlib

pathlib.Path("mmis.pic.yml").write_text(netlist)
gf.read.from_yaml("mmis.pic.yml").name
```

## Placing instances

The `placements` section positions each instance. Anything left out sits at the
origin, and `rotation` and `mirror` are read the same way.

```gdsf
mmis = """
name: mmis
instances:
  mmi_long:
    component: mmi1x2
    settings:
      width_mmi: 4.5
      length_mmi: 10
  mmi_short:
    component: mmi1x2
    settings:
      width_mmi: 4.5
      length_mmi: 5
placements:
  mmi_long:
    x: 100
    y: 100
  mmi_short:
    rotation: 180
"""

gf.read.from_yaml(mmis).plot()
```

## Connecting instances

A `connections` section welds one instance's port to another's, written
`source,port: destination,port`, so the destination moves to meet the source.

```gdsf
two_straights = """
name: two_straights
instances:
  s1:
    component: straight
    settings:
      length: 10
  s2:
    component: straight
    settings:
      length: 5
connections:
  s1,o2: s2,o1
"""

gf.read.from_yaml(two_straights).plot()
```

## Routing

A `routes` section runs a routing strategy between named ports. The `links` map
pairs terminals, and `settings` configure the route — here a `strip`
cross-section between the two MMIs. The router materializes the bends and
straights it needs and places them in the composed cell.

```gdsf
routes = """
name: routes_mmi
instances:
  mmi_bottom:
    component: mmi2x2
  mmi_top:
    component: mmi2x2
placements:
  mmi_top:
    x: 100
    y: 100
routes:
  optical:
    links:
      mmi_bottom,o4: mmi_top,o1
      mmi_bottom,o3: mmi_top,o2
    settings:
      cross_section: strip
"""

gf.read.from_yaml(routes).plot()
```

## A netlist as a cell factory

`cell_from_yaml` wraps a netlist in a factory function, so a YAML description
behaves like a Python cell you can call again — the same library of cells builds
it, called the same way.

```gdsf
from gdsfactory.read.from_yaml import cell_from_yaml

mmi_cell = cell_from_yaml(mmis)
c = mmi_cell()
c.plot()
```

## Export back to YAML

`Component.write_netlist` writes a composed cell back out as `.pic.yml` text,
through the same Rust path, and the text reads back into a component. The flat
export records instances, placements and connections; it does not replay a
route.

```gdsf
import io

buffer = io.StringIO()
gf.read.from_yaml(two_straights).write_netlist(buffer)
exported = buffer.getvalue()
print(exported)
```

```gdsf
gf.read.from_yaml(exported).get_netlist()["instances"]
```

## Next

- [Cells, naming and caching](cells.md) — how `@cell` names and stores the cells
  a netlist references.
- [Routing in Python](routing.md) — plan port pairs and call a materializer directly. For one-call strategies, see [legacy routing](routing-legacy.md).
- [Paths and cross-sections](paths.md) — the profiles a route's `settings`
  select.
- [Migrating from gdsfactory9](../migration/index.md) — what differs from
  gdsfactory9's YAML importer.
