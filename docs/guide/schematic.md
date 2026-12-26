# Schematic

A **schematic** is a graph representation of a circuit: the cells you place are
nodes, and the port-to-port connections between them are edges. Above a handful
of parts the graph is easier to reason about than the layout — you can see the
design intent, and you can rebuild the same circuit from the description rather
than from a Python recipe.

gdsfactory10 keeps this graph for every component. Each cell records the children it
placed, where each one sits, and which of their ports meet, and
`Component.get_netlist()` returns it as a plain dict with `instances`,
`placements`, `connections`, `nets` and `ports`. That is the same `.pic.yml`
shape `gf.read.from_yaml` reads, so a schematic is both something you inspect
and something you build from.

This page builds a circuit from a netlist document, reads a component's own
netlist back out, and projects it as a graph through `gf.schematic`.

## A circuit from a netlist

A netlist document lists the `instances` to place — each naming the cell it
builds and the `settings` to call it with — then positions them in `placements`
and welds ports in `connections`, written `instance,port: instance,port`.

```gdsf
import gdsfactory as gf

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
placements:
  s1:
    x: 0
    y: 0
  s2:
    x: 20
    y: 0
connections:
  s1,o2: s2,o1
"""

c = gf.read.from_yaml(two_straights)
c.plot()
```

`connections` moves the destination so its port meets the source. Anything a
placement leaves out sits at the origin, so the same circuit without the
`connections` line would overlap its two waveguides.

```gdsf
gf.read.from_yaml(two_straights.replace("connections:\n  s1,o2: s2,o1\n", "")).plot()
```

## Reading a component's netlist

Every component — however it was built — hands its graph back through
`get_netlist`. It reads the same as the method `Component.get_netlist`, and the
instance names are the netlist's own keys, so a circuit described in YAML keeps
readable names.

```gdsf
from gdsfactory.get_netlist import get_netlist

netlist = get_netlist(c)
list(netlist)
```

Each instance names its factory (the fully qualified path by default) and the
settings it was called with:

```gdsf
netlist["instances"]["s1"]
```

The `placements` section records where each instance sits, and `connections`
and `nets` record how their ports meet — a net is a pair of `instance,port`
strings:

```gdsf
netlist["placements"]["s2"], netlist["connections"], netlist["nets"]
```

`ports` exposes the component's own interface, each one pointing at the child
port it comes from:

```gdsf
netlist["ports"]
```

## Routes between instances

A `routes` section asks a routing strategy to draw the connection. Here a
`strip` route joins two MMIs, materialising the bends and straights it needs as
instances of the composed cell.

```gdsf
routed = """
name: routed_mmis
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

gf.read.from_yaml(routed).plot()
```

## The schematic graph

`gf.schematic.Schematic` fills itself from a component's circuit, and its
helpers project that graph. `to_graphviz` renders it as Graphviz DOT text —
each node's ports come from the project's store, so no graphviz dependency is
needed.

```gdsf
from gdsfactory import schematic

s = schematic.Schematic()
s.from_component(c)
print(schematic.to_graphviz(s.netlist.instances, s.placements, s.nets))
```

`to_yaml_graph_networkx` returns the same graph as `(edges, labels, positions)`
— a plain tuple rather than a networkx object:

```gdsf
edges, labels, positions = schematic.to_yaml_graph_networkx(s.netlist, s.nets)
edges, positions
```

`plot_graphviz` writes the DOT source to a file and returns its path, the
gdsfactory10 stand-in for gdsfactory9's inline graphviz plot:

```gdsf
path = schematic.plot_graphviz(schematic.to_graphviz(s.netlist.instances, s.placements, s.nets))
print(path.read_text().splitlines()[0])
```

## A netlist as a cell factory

`cell_from_yaml` wraps a netlist in a factory, so a YAML description behaves
like a Python `@cell` you can call again — the same library of cells builds it,
called the same way.

```gdsf
from gdsfactory.read.from_yaml import cell_from_yaml

straights_cell = cell_from_yaml(two_straights)
straights_cell().plot()
```

## Writing a netlist back

`Component.write_netlist` writes a composed cell back out as `.pic.yml` text,
through the same Rust path the importer reads. The flat export records
instances, placements and connections; it does not replay a route.

```gdsf
import io

buffer = io.StringIO()
c.write_netlist(buffer)
exported = buffer.getvalue()
print(exported)
```

## Next

- [Components from YAML](yaml-components.md) — the `.pic.yml` dialect in full.
- [Hierarchy and references](references.md) — how cells compose into cells.
- [Routing in Python](routing.md) — plan port pairs and call a materializer directly. For one-call strategies, see [legacy routing](routing-legacy.md).
- [Migrating from gdsfactory9](../migration/index.md) — what differs from
  gdsfactory9's schematic-driven layout.

## Model laws and symbol artwork

A `@gf.model` declaration links a model to cells (`cells=[...]`), declares its
ports (`ports={name: stub}`) and names the symbol it draws (`symbol=...`). The
SDK records the declaration and never runs its body; evaluating the model is
left to a downstream runtime. Keep the layout ports, the model's ports and the
symbol's anchors consistent.
