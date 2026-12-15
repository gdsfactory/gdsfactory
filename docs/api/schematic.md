# schematic

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

4 mirrored callable(s) · 4 with runnable examples.

## `gdsfactory.schematic.plot_graphviz`

```python
def plot_graphviz(graph: Annotated[str, MirrorTypeDivergence("gdsfactory10 takes DOT source str instead of gdsfactory9's graphviz.Digraph")], interactive: bool = False, splines: str = 'ortho') -> Annotated[Path, MirrorTypeDivergence("gdsfactory10 returns Path to the written .dot file instead of gdsfactory9's None")]
```

*Source: [`python/gdsfactory/schematic.py:485`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/schematic.py#L485)*

Write the DOT source to a file, as gdsfactory9's `plot_graphviz`.

Re-modeled: gdsfactory10 has no graphviz/IPython, so `graph` is the DOT text (from
`to_graphviz`), written to a temporary `.dot` file whose path is returned.

Args:
    graph: [type_divergence: gdsfactory10 takes DOT source str instead of gdsfactory9's graphviz.Digraph] DOT graph source string.
    interactive: Interactive.
    splines: Splines.

Returns:
    [type_divergence: gdsfactory10 returns Path to the written .dot file instead of gdsfactory9's None] Path to the written `.dot` file.

!!! note "Argument dispositions"
    - **Type divergence (review):** `graph` (gdsfactory10 takes DOT source str instead of gdsfactory9's graphviz.Digraph); `return` (gdsfactory10 returns Path to the written .dot file instead of gdsfactory9's None)

```gdsf
import gdsfactory as gf
from gdsfactory.schematic import plot_graphviz, to_graphviz

nl = gf.components.mzi().get_netlist()
dot = to_graphviz(nl.get("instances", {}), nl.get("placements", {}), nl.get("nets", []))
str(plot_graphviz(dot)).endswith(".dot")
```

## `gdsfactory.schematic.to_graphviz`

```python
def to_graphviz(instances: dict[str, Instance], placements: dict[str, Placement], nets: list[Net], show_ports: bool = True) -> Annotated[str, MirrorTypeDivergence("gdsfactory10 returns DOT source str instead of gdsfactory9's graphviz.Digraph")]
```

*Source: [`python/gdsfactory/schematic.py:294`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/schematic.py#L294)*

A Graphviz DOT source for the netlist graph, as gdsfactory9's `to_graphviz`.

Re-modeled: returns the DOT text (a `str`) rather than a graphviz `Digraph`,
so gdsfactory10 takes no graphviz dependency; the node's ports come from the
project's store.

Args:
    instances: Instances.
    placements: Placements.
    nets: Nets.
    show_ports: Show ports.

Returns:
    [type_divergence: gdsfactory10 returns DOT source str instead of gdsfactory9's graphviz.Digraph] DOT graph source string.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 returns DOT source str instead of gdsfactory9's graphviz.Digraph)

```gdsf
import gdsfactory as gf
from gdsfactory.schematic import to_graphviz

nl = gf.components.mzi().get_netlist()
dot = to_graphviz(nl.get("instances", {}), nl.get("placements", {}), nl.get("nets", []))
dot.splitlines()[0]
```

## `gdsfactory.schematic.to_yaml_graph_networkx`

```python
def to_yaml_graph_networkx(netlist: Netlist, nets: list[Net]) -> Annotated[tuple[list[tuple[str, str]], dict[str, str], dict[str, tuple[float, float]]], MirrorTypeDivergence("gdsfactory10 returns edge list list[tuple[str, str]] instead of gdsfactory9's nx.Graph")]
```

*Source: [`python/gdsfactory/schematic.py:424`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/schematic.py#L424)*

The netlist graph as `(edges, labels, positions)`, as gdsfactory9's.

Re-modeled: `edges` is a list of `(instance, instance)` tuples rather than
a networkx `Graph`, so gdsfactory10 takes no networkx dependency.

Args:
    netlist: Netlist.
    nets: Nets.

Returns:
    [type_divergence: gdsfactory10 returns edge list list[tuple[str, str]] instead of gdsfactory9's nx.Graph] Tuple of `(edges, labels, positions)`.

!!! note "Argument dispositions"
    - **Type divergence (review):** `return` (gdsfactory10 returns edge list list[tuple[str, str]] instead of gdsfactory9's nx.Graph)

```gdsf
from gdsfactory.schematic import Net, Netlist, Placement, to_yaml_graph_networkx

nl = Netlist(
    connections={"a,o2": "b,o1"},
    placements={"a": Placement(x=0, y=0), "b": Placement(x=10, y=0)},
)
edges, labels, positions = to_yaml_graph_networkx(nl, [Net(p1="a,o2", p2="b,o1")])
(edges, labels)
```

## `gdsfactory.schematic.write_schema`

```python
def write_schema(model: Annotated[type[DataclassInstance], MirrorTypeDivergence("gdsfactory10 takes a dataclass type instead of gdsfactory9's pydantic BaseModel")] = Netlist, schema_path_json: Path | None = None) -> None
```

*Source: [`python/gdsfactory/schematic.py:373`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/schematic.py#L373)*

Write the model's JSON schema, as gdsfactory9's `write_schema`.

Re-modeled: a dataclass-derived JSON schema (no pydantic); gdsfactory10 has no
default path, so `schema_path_json` is required. Only the JSON is written
(the YAML needs PyYAML).

Args:
    model: [type_divergence: gdsfactory10 takes a dataclass type instead of gdsfactory9's pydantic BaseModel] Dataclass model type.
    schema_path_json: Output JSON schema path.

Returns:
    None.

!!! note "Argument dispositions"
    - **Type divergence (review):** `model` (gdsfactory10 takes a dataclass type instead of gdsfactory9's pydantic BaseModel)

```gdsf
import pathlib
from gdsfactory.schematic import write_schema

out = pathlib.Path("netlist_schema.json")
write_schema(schema_path_json=out)
out.exists()
```
