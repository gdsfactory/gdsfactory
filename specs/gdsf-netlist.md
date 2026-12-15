# `gdsf-netlist` crate

Path: `crates/gdsf-netlist`. A library (`gdsf_netlist`).

The LVS comparison netlist: the connectivity subset an LVS engine compares,
independent of any schematic format. A stored layout's extraction and a
circuit's projection are both this shape, so they compare directly. It is
UI-free and **wasm-safe** (only `serde` and `indexmap`), so the projection can
run under Pyodide.

## Types

- `InstancePort { instance, port }` — a port on an instance.
- `Net { p1, p2 }` — one pairwise connection.
- `ExtractedNetlist { instances, nets, ports }` — `instances` maps a name to a
  component, `nets` are pairwise edges, `ports` maps a top-level port name to
  the instance port it lands on.
- `InstancePorts { instance, ports }` / `InstancePortRef` — a single port or a
  group of electrically equivalent ports, for a merged LVS error.
- `Schematic { netlist, placements, cells_to_expand }` — what a run compares:
  the netlist, the instance schematic placements in microns, and the layout
  cell names whose hierarchy the extraction must expand.
- `Layer`, `PortInfo`, `PortPositions`, `SchematicPlacements`, `ComponentPorts`
  and `ShortOverlap` — the supporting geometry/port shapes.

## Helpers

- `simplify_cell_name(name)` — strip a gdsfactory10 store key (`<name>$<16 hex>`) or a
  content address (`<name>@<16 hex>`), then a `_gdsfactory` tail and the first
  `_Uppercase` parameter suffix: the same simplification extraction applies, so
  a projected component name matches a layout cell. Stripping the hash is what
  lets the LVS pair a layout instance (`<store cell>_<x>_<y>`) with the same
  instance's schematic name (the leaf).
- `count_ports_from_nets(netlist)` — the unique ports per instance from
  connectivity.
- `count_instance_ports(netlist, component_ports)` — the port count per
  instance, from GDS metadata when known and from connectivity otherwise.
- `HIERARCHY_SEPARATOR` (`~`) — the separator for a flattened instance name.

`InstancePort`, `InstancePorts` and `InstancePortRef` serialize as their
`"instance,port"` / `"instance,{p1,p2}"` wire form.
