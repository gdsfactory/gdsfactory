"""gdsfactory10's mirror of gdsfactory9's ``schematic.py``.

gdsfactory9's schematic is pydantic; gdsfactory10 re-models it as dataclasses (no
pydantic) and fills it from the Rust circuit's ``get_dschematic()`` dict. The graphviz/networkx projections and the pydantic JSON
schema stay in review (those dependencies are outside numpy).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from _typeshed import DataclassInstance


if TYPE_CHECKING:
    pass
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, TypedDict, Union, cast

from gdsfactory._gdsf import Component
from gdsfactory._migration import MirrorTypeDivergence, mirrors

__all__ = [
    "Array",
    "Bundle",
    "GridArray",
    "Instance",
    "Link",
    "Net",
    "Netlist",
    "OrthogonalGridArray",
    "Placement",
    "Schematic",
    "plot_graphviz",
    "to_graphviz",
    "to_yaml_graph_networkx",
    "write_schema",
]


@dataclass
class OrthogonalGridArray:
    """An orthogonal grid array config, as gdsfactory9's."""

    columns: int = 1
    rows: int = 1
    column_pitch: float = 0
    row_pitch: float = 0


@dataclass
class GridArray:
    """A non-orthogonal grid array config, as gdsfactory9's."""

    num_a: int = 1
    num_b: int = 1
    pitch_a: tuple[float, float] = (1.0, 0.0)
    pitch_b: tuple[float, float] = (0.0, 1.0)


Array = Union[OrthogonalGridArray, GridArray]
"""A grid array config, as gdsfactory's `Array`."""


class _OrthogonalData(TypedDict, total=False):
    columns: int
    rows: int
    column_pitch: float
    row_pitch: float


class _GridData(TypedDict, total=False):
    num_a: int
    num_b: int
    pitch_a: tuple[float, float]
    pitch_b: tuple[float, float]


class _InstanceData(TypedDict, total=False):
    component: str
    settings: dict[str, object]
    info: dict[str, object]
    array: Array | _GridData | _OrthogonalData | None
    virtual: bool


class _PlacementData(TypedDict, total=False):
    anchor: dict[str, str]
    x: float | str | None
    y: float | str | None
    xmin: float | str | None
    ymin: float | str | None
    xmax: float | str | None
    ymax: float | str | None
    dx: float
    dy: float
    orientation: float
    rotation: float
    mirror: bool | str | float


def _array_from_dict(
    value: Array | _GridData | _OrthogonalData | None,
) -> GridArray | OrthogonalGridArray | None:
    if value is None or isinstance(value, (GridArray, OrthogonalGridArray)):
        return value
    if "columns" in value or "rows" in value:
        return OrthogonalGridArray(**cast(_OrthogonalData, value))
    return GridArray(**cast(_GridData, value))


@dataclass
class Instance:
    """An instance of a component, as gdsfactory9's."""

    component: str = ""
    settings: dict[str, object] = field(default_factory=dict)
    info: dict[str, object] = field(default_factory=dict)
    array: Array | None = None
    virtual: bool = False

    @classmethod
    def from_dict(cls, value: _InstanceData) -> "Instance":
        return cls(
            component=value.get("component", ""),
            settings=dict(value.get("settings") or {}),
            info=dict(value.get("info") or {}),
            array=_array_from_dict(value.get("array")),
            virtual=bool(value.get("virtual", False)),
        )


@dataclass
class Placement:
    """A placement of an instance, as gdsfactory9's."""

    x: str | float | None = None
    y: str | float | None = None
    xmin: str | float | None = None
    ymin: str | float | None = None
    xmax: str | float | None = None
    ymax: str | float | None = None
    dx: float = 0
    dy: float = 0
    port: str | None = None
    rotation: float = 0
    mirror: bool | str | float = False

    def __getitem__(self, key: str) -> float | str | None:
        return getattr(self, key, 0)

    @classmethod
    def from_dict(cls, value: _PlacementData) -> "Placement":
        anchor = value.get("anchor")
        port = anchor.get("port") if isinstance(anchor, dict) else None
        return cls(
            x=value.get("x"),
            y=value.get("y"),
            xmin=value.get("xmin"),
            ymin=value.get("ymin"),
            xmax=value.get("xmax"),
            ymax=value.get("ymax"),
            dx=float(value.get("dx", 0) or 0),
            dy=float(value.get("dy", 0) or 0),
            port=port,
            rotation=float(value.get("orientation", value.get("rotation", 0)) or 0),
            mirror=value.get("mirror", False),
        )


@dataclass
class Bundle:
    """A routing bundle, as gdsfactory9's."""

    links: dict[str, str] = field(default_factory=dict)
    settings: dict[str, object] = field(default_factory=dict)
    routing_strategy: str = "route_bundle"


@dataclass
class Net:
    """A net between two ports, as gdsfactory9's."""

    p1: str = ""
    p2: str = ""
    settings: dict[str, object] = field(default_factory=dict)
    name: str | None = None


@dataclass
class Netlist:
    """A netlist-defined component, as gdsfactory9's."""

    pdk: str = ""
    instances: dict[str, Instance] = field(default_factory=dict)
    placements: dict[str, Placement] = field(default_factory=dict)
    connections: dict[str, str] = field(default_factory=dict)
    routes: dict[str, Bundle] = field(default_factory=dict)
    name: str | None = None
    info: dict[str, object] = field(default_factory=dict)
    ports: dict[str, str] = field(default_factory=dict)
    settings: dict[str, object] = field(default_factory=dict)
    nets: list[Net] = field(default_factory=list)
    warnings: dict[str, object] = field(default_factory=dict)


@dataclass
class Link:
    """A link between two instances, as gdsfactory9's."""

    instance1: str = ""
    instance2: str = ""
    port1: str = ""
    port2: str = ""


def _port_ref(value: dict[str, object]) -> str:
    return f"{value.get('instance', '')},{value.get('port', '')}"


@dataclass
class Schematic:
    """A schematic, as gdsfactory9's, filled from the Rust circuit."""

    netlist: Netlist = field(default_factory=Netlist)
    nets: list[Net] = field(default_factory=list)
    placements: dict[str, Placement] = field(default_factory=dict)
    links: list[Link] = field(default_factory=list)

    def add_instance(
        self, name: str, instance: Instance, placement: Placement | None = None
    ) -> None:
        self.netlist.instances[name] = instance
        if placement:
            self.add_placement(name, placement)

    def add_placement(self, instance_name: str, placement: Placement) -> None:
        """Add a placement for an instance."""
        self.placements[instance_name] = placement
        self.netlist.placements[instance_name] = placement

    def add_net(self, net: Net) -> None:
        """Add a net between two ports."""
        self.nets.append(net)
        if net.name not in self.netlist.routes:
            self.netlist.routes[net.name] = Bundle(
                links={net.p1: net.p2}, settings=net.settings
            )
        else:
            self.netlist.routes[net.name].links[net.p1] = net.p2

    def from_component(self, component: Component) -> None:
        """Fill the schematic from a component's Rust circuit.

        Reads `component.get_dschematic()` (the Rust `gdsf-dschematic` model) and maps it onto gdsfactory9's shape.
        """
        data = component.get_dschematic()
        if isinstance(data, str):
            import json

            data = json.loads(data)
        self.netlist = Netlist(
            name=data.get("name"),
            instances={
                name: Instance.from_dict(value)
                for name, value in (data.get("instances") or {}).items()
            },
            placements={
                name: Placement.from_dict(value)
                for name, value in (data.get("placements") or {}).items()
            },
            ports=data.get("ports") or {},
            info=data.get("info") or {},
        )
        self.placements = dict(self.netlist.placements)
        for value in data.get("routes") or {}:
            self.netlist.routes[value] = Bundle()
        for value in data.get("nets") or []:
            members = value.get("net") or []
            if len(members) != 2:
                continue
            self.add_net(
                Net(
                    p1=_port_ref(members[0]),
                    p2=_port_ref(members[1]),
                    name=value.get("route"),
                )
            )


@mirrors(
    "gdsfactory.schematic.to_graphviz",
    type_divergence={
        "return": "gdsfactory10 returns DOT source str instead of gdsfactory9's graphviz.Digraph"
    },
)
def to_graphviz(
    instances: dict[str, Instance],
    placements: dict[str, Placement],
    nets: list[Net],
    show_ports: bool = True,
) -> Annotated[
    str,
    MirrorTypeDivergence(
        "gdsfactory10 returns DOT source str instead of gdsfactory9's graphviz.Digraph"
    ),
]:
    """A Graphviz DOT source for the netlist graph, as gdsfactory9's `to_graphviz`.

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

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.schematic import to_graphviz

        nl = gf.components.mzi().get_netlist()
        dot = to_graphviz(nl.get("instances", {}), nl.get("placements", {}), nl.get("nets", []))
        dot.splitlines()[0]
        ```
    """
    from gdsfactory._resolve import get_component

    all_ports = {}
    for name, instance in instances.items():
        component = (
            instance.component
            if hasattr(instance, "component")
            else instance["component"]
        )
        all_ports[name] = list(get_component(component).ports)

    def _value(
        placement: Placement | dict[str, str | float | None], key: str
    ) -> float | str | None:
        return getattr(placement, key) if hasattr(placement, key) else placement[key]

    lines = [
        'digraph "Netlist Diagram" {',
        '  graph [dpi="300", layout="neato", overlap="false"]',
    ]
    for node, placement in placements.items():
        ports = all_ports.get(node, [])
        if not ports or not show_ports:
            label = node
        else:
            label = " | ".join(f"<{port.name}> {port.name}" for port in ports)
            label = f"{{ {label} }}"
        x, y = _value(placement, "x"), _value(placement, "y")
        lines.append(f'  "{node}" [label="{label}", pos="{x},{y}!", shape="record"]')
    for net in nets:
        p1 = getattr(net, "p1", None) or net["p1"]
        p2 = getattr(net, "p2", None) or net["p2"]
        lines.append(f'  "{p1}" -> "{p2}" [dir="none"]')
    lines.append("}")
    return "\n".join(lines) + "\n"


@mirrors(
    "gdsfactory.schematic.write_schema",
    type_divergence={
        "model": "gdsfactory10 takes a dataclass type instead of gdsfactory9's pydantic BaseModel"
    },
)
def write_schema(
    model: Annotated[
        type[DataclassInstance],
        MirrorTypeDivergence(
            "gdsfactory10 takes a dataclass type instead of gdsfactory9's pydantic BaseModel"
        ),
    ] = Netlist,
    schema_path_json: Path | None = None,
) -> None:
    """Write the model's JSON schema, as gdsfactory9's `write_schema`.

    Re-modeled: a dataclass-derived JSON schema (no pydantic); gdsfactory10 has no
    default path, so `schema_path_json` is required. Only the JSON is written
    (the YAML needs PyYAML).

    Args:
        model: [type_divergence: gdsfactory10 takes a dataclass type instead of gdsfactory9's pydantic BaseModel] Dataclass model type.
        schema_path_json: Output JSON schema path.

    Returns:
        None.

    Example:
        ```gdsf
        import pathlib
        from gdsfactory.schematic import write_schema

        out = pathlib.Path("netlist_schema.json")
        write_schema(schema_path_json=out)
        out.exists()
        ```
    """
    import dataclasses
    import json
    import pathlib

    if schema_path_json is None:
        raise ValueError(
            "gdsfactory10 has no default schema path; pass schema_path_json"
        )
    properties = {f.name: {} for f in dataclasses.fields(model)}
    schema = {"title": model.__name__, "type": "object", "properties": properties}
    pathlib.Path(schema_path_json).write_text(
        json.dumps(schema, indent=2) + "\n", encoding="utf-8"
    )


@mirrors(
    "gdsfactory.schematic.to_yaml_graph_networkx",
    type_divergence={
        "return": "gdsfactory10 returns edge list list[tuple[str, str]] instead of gdsfactory9's nx.Graph"
    },
)
def to_yaml_graph_networkx(
    netlist: Netlist,
    nets: list[Net],
) -> Annotated[
    tuple[list[tuple[str, str]], dict[str, str], dict[str, tuple[float, float]]],
    MirrorTypeDivergence(
        "gdsfactory10 returns edge list list[tuple[str, str]] instead of gdsfactory9's nx.Graph"
    ),
]:
    """The netlist graph as `(edges, labels, positions)`, as gdsfactory9's.

    Re-modeled: `edges` is a list of `(instance, instance)` tuples rather than
    a networkx `Graph`, so gdsfactory10 takes no networkx dependency.

    Args:
        netlist: Netlist.
        nets: Nets.

    Returns:
        [type_divergence: gdsfactory10 returns edge list list[tuple[str, str]] instead of gdsfactory9's nx.Graph] Tuple of `(edges, labels, positions)`.

    Example:
        ```gdsf
        from gdsfactory.schematic import Net, Netlist, Placement, to_yaml_graph_networkx

        nl = Netlist(
            connections={"a,o2": "b,o1"},
            placements={"a": Placement(x=0, y=0), "b": Placement(x=10, y=0)},
        )
        edges, labels, positions = to_yaml_graph_networkx(nl, [Net(p1="a,o2", p2="b,o1")])
        (edges, labels)
        ```
    """
    connections = netlist.connections
    placements = netlist.placements
    edges = [
        (key.rsplit(",", 1)[0], value.rsplit(",", 1)[0])
        for key, value in connections.items()
    ]
    positions = {}
    labels = {}
    for node, placement in placements.items():
        x = getattr(placement, "x", None)
        y = getattr(placement, "y", None)
        positions[node] = (x, y)
        labels[node] = node.split(",")[0]
    for net in nets:
        p1 = getattr(net, "p1", None) or net["p1"]
        p2 = getattr(net, "p2", None) or net["p2"]
        edge = (p1.split(",")[0], p2.split(",")[0])
        if edge not in edges:
            edges.append(edge)
    return edges, labels, positions


@mirrors(
    "gdsfactory.schematic.plot_graphviz",
    type_divergence={
        "graph": "gdsfactory10 takes DOT source str instead of gdsfactory9's graphviz.Digraph",
        "return": "gdsfactory10 returns Path to the written .dot file instead of gdsfactory9's None",
    },
)
def plot_graphviz(
    graph: Annotated[
        str,
        MirrorTypeDivergence(
            "gdsfactory10 takes DOT source str instead of gdsfactory9's graphviz.Digraph"
        ),
    ],
    interactive: bool = False,
    splines: str = "ortho",
) -> Annotated[
    Path,
    MirrorTypeDivergence(
        "gdsfactory10 returns Path to the written .dot file instead of gdsfactory9's None"
    ),
]:
    """Write the DOT source to a file, as gdsfactory9's `plot_graphviz`.

    Re-modeled: gdsfactory10 has no graphviz/IPython, so `graph` is the DOT text (from
    `to_graphviz`), written to a temporary `.dot` file whose path is returned.

    Args:
        graph: [type_divergence: gdsfactory10 takes DOT source str instead of gdsfactory9's graphviz.Digraph] DOT graph source string.
        interactive: Interactive.
        splines: Splines.

    Returns:
        [type_divergence: gdsfactory10 returns Path to the written .dot file instead of gdsfactory9's None] Path to the written `.dot` file.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.schematic import plot_graphviz, to_graphviz

        nl = gf.components.mzi().get_netlist()
        dot = to_graphviz(nl.get("instances", {}), nl.get("placements", {}), nl.get("nets", []))
        str(plot_graphviz(dot)).endswith(".dot")
        ```
    """
    import pathlib
    import tempfile

    valid_splines = ["ortho", "spline", "line", "polyline", "curved"]
    if splines not in valid_splines:
        raise ValueError(f"Invalid splines value. Choose from {valid_splines}")
    path = pathlib.Path(tempfile.mkdtemp()) / "netlist.dot"
    path.write_text(graph if isinstance(graph, str) else str(graph), encoding="utf-8")
    return path
