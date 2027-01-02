"""gdsfactory10's mirror of gdsfactory9's ``get_netlist.py``."""

from __future__ import annotations

from collections.abc import Container
from typing import TYPE_CHECKING, Annotated, Literal, Protocol, TypedDict, cast

from gdsfactory import _gdsf
from gdsfactory._migration import (
    MirrorAdded,
    MirrorRemoved,
    MirrorTypeDivergence,
    mirrors,
)
from gdsfactory.name import get_instance_name_from_alias as legacy_namer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gdsfactory._gdsf import Component


__all__ = [
    "ComponentNamer",
    "CountedNamer",
    "CountedNetlistNamer",
    "ErrorBehavior",
    "FlexiblePortMatcher",
    "Instance",
    "InstanceNamer",
    "MatchResult",
    "NetlistNamer",
    "OriginalNamer",
    "PortCenterMatcher",
    "PortMatcher",
    "SmartNamer",
    "SmartPortMatcher",
    "cell_namer",
    "factory_namer",
    "function_namer",
    "get_netlist",
    "get_netlist_recursive",
    "legacy_namer",
]


class ComponentNamer(Protocol):
    """Protocol for naming components in netlists."""

    def __call__(self, cell: _gdsf.Component) -> str: ...


class InstanceNamer(Protocol):
    """Protocol for naming instances in netlists."""

    def __call__(self, inst: "Instance") -> str: ...


class NetlistNamer(Protocol):
    """Protocol for naming cells in recursive netlists."""

    def __call__(self, cell: _gdsf.Component) -> str: ...


class PortMatcher(Protocol):
    """Protocol for determining if two ports are connected."""

    def __call__(self, port1: _gdsf.Port, port2: _gdsf.Port) -> "MatchResult": ...


ErrorBehavior = Literal["ignore", "warn", "error"]
"""What to do on a multi-connect or dangling port."""


Instance = _gdsf.Instance | dict[str, object]


class _Netlist(TypedDict, total=False):
    instances: dict[str, dict[str, object]]
    nets: Sequence[dict[str, str]]
    ports: dict[str, str]
    placements: dict[str, dict[str, object]]
    connections: dict[str, str]


"""A netlist instance; gdsfactory names a kfactory instance, gdsfactory10 the Rust one."""


MatchResult = bool | dict[str, object]
"""A port-matcher's result."""


def _instname(inst: Instance) -> str | None:
    """A netlist instance's name (a gdsfactory10 instance is a mapping or object)."""
    if isinstance(inst, dict):
        name = inst.get("name") or inst.get("instance")
        return name if isinstance(name, str) else None
    return getattr(inst, "name", None)


def _instcomponent(
    inst: Instance, component_namer: ComponentNamer | None = None
) -> str:
    """A netlist instance's component name: a mapping's `component`, or the
    placed cell's short name (its function name, else `component_namer`'s),
    as gdsfactory9's `_short_component_name`."""
    if isinstance(inst, dict):
        return str(inst.get("component", ""))
    cell = getattr(inst, "cell", None)
    if cell is None:
        return str(getattr(inst, "component", ""))
    try:
        name = getattr(cell, "function_name", None)
    except ValueError:
        name = None
    if name:
        return str(name)
    namer = component_namer or function_namer
    return str(namer(cell))


def _clean_instname(name: str | None) -> str:
    """A safe instance name, as gdsfactory9's: punctuation mapped or dropped,
    anything else non-alphanumeric to `_`, and a leading digit prefixed."""
    if name is None:
        import secrets

        return f"unnamed_{secrets.token_hex(4)}"
    replace_map = {" ": "_", "!": "", "?": "", "#": "_", "%": "_", "(": "", ")": "", "*": "_", ",": "_", "-": "m", ".": "p", "/": "_", ":": "_", "=": "", "@": "_", "[": "", "]": "", "{": "", "}": "", "$": ""}  # fmt: skip
    for key, value in replace_map.items():
        name = name.replace(key, value)
    import re

    name = re.sub("[^a-zA-Z0-9]", "_", name)
    if name and name[0] in "0123456789":
        name = f"_{name}"
    return name


class OriginalNamer:
    """Names instances using their original instance name."""

    def __init__(self) -> None:
        self._instance_names: dict[str | None, str] = {}
        self._rev_instance_names: dict[str, str | None] = {}

    def __call__(self, inst: Instance) -> str:
        inst_name = _instname(inst)
        if inst_name in self._instance_names:
            return self._instance_names[inst_name]
        name = self._instance_names[inst_name] = _clean_instname(inst_name)
        self._rev_instance_names[name] = inst_name
        return name


class CountedNamer:
    """Names instances using their component name with numeric suffixes."""

    def __init__(self, component_namer: ComponentNamer) -> None:
        self._component_namer = component_namer
        self._instance_names: dict[str | None, str] = {}
        self._rev_instance_names: dict[str, str | None] = {}

    def __call__(self, inst: Instance) -> str:
        inst_name = _instname(inst)
        if inst_name in self._instance_names:
            return self._instance_names[inst_name]
        compname = _instcomponent(inst, self._component_namer) or "instance"
        name = _instname_from_compname(compname, self._rev_instance_names)
        name = self._instance_names[inst_name] = _clean_instname(name)
        self._rev_instance_names[name] = inst_name
        return name


class SmartNamer:
    """Names instances by component name if auto-generated, else the instance name."""

    def __init__(self, component_namer: ComponentNamer) -> None:
        self._component_namer = component_namer
        self._instance_names: dict[str | None, str] = {}
        self._rev_instance_names: dict[str, str | None] = {}

    def __call__(self, inst: Instance) -> str:
        inst_name = _instname(inst)
        if inst_name in self._instance_names:
            return self._instance_names[inst_name]
        compname = _instcomponent(inst, self._component_namer)
        if inst_name is not None and compname and inst_name.startswith(f"{compname}_"):
            name = _instname_from_compname(compname, self._rev_instance_names)
        else:
            name = inst_name
        cleaned = self._instance_names[inst_name] = _clean_instname(name)
        self._rev_instance_names[cleaned] = inst_name
        return cleaned


def _instname_from_compname(compname: str, used: Container[str]) -> str:
    """`compname`, or `compname2`, `compname3`, ... when taken (a name already
    ending on a digit takes `_2`), as gdsfactory9's."""
    if compname not in used:
        return compname
    import re

    basename = re.sub("[0-9]*$", "", compname)
    if basename != compname:
        basename = f"{compname}_"
    index = 2
    while (name := f"{basename}{index}") in used:
        index += 1
    return name


class CountedNetlistNamer:
    """Names cells with counting for uniqueness in recursive netlists."""

    def __init__(self, component_namer: ComponentNamer) -> None:
        self._component_namer = component_namer
        self._cell_names: dict[str, str] = {}
        self._used_names: set[str] = set()

    def __call__(self, cell: _gdsf.Component) -> str:
        if cell.name in self._cell_names:
            return self._cell_names[cell.name]
        base = self._component_namer(cell)
        if not _has_instances(cell):
            name = base
        else:
            name = self._get_unique_name(base)
        self._cell_names[cell.name] = name
        self._used_names.add(name)
        return name

    def _get_unique_name(self, base: str) -> str:
        if base not in self._used_names:
            return base
        import re

        basename = re.sub("[0-9]*$", "", base)
        if basename != base:
            basename = f"{base}_"
        index = 2
        while (name := f"{basename}{index}") in self._used_names:
            index += 1
        return name


def _has_instances(cell: _gdsf.Component) -> bool:
    """Whether a component has references (gdsfactory9's `_has_instances`)."""
    return bool(getattr(cell, "insts", {}) or {})


def _angle_difference(angle1: float, angle2: float) -> float:
    """The difference between two angles, normalized to [-180, 180]."""
    diff = angle2 - angle1
    while diff < -180:
        diff += 360
    while diff > 180:
        diff -= 360
    return diff


class PortCenterMatcher:
    """Matches ports by cross-section and center position.

    Re-modeled: gdsfactory10 ports carry a cross-section, not a `port_type`.
    """

    def __init__(self, tolerance_dbu: int = 2) -> None:
        self.tolerance_dbu = tolerance_dbu

    def __call__(self, port1: _gdsf.Port, port2: _gdsf.Port) -> bool:
        if port1.cross_section_name != port2.cross_section_name:
            return False
        (x1, y1) = port1.center
        (x2, y2) = port2.center
        return abs(x2 - x1) < self.tolerance_dbu and abs(y2 - y1) < self.tolerance_dbu


class SmartPortMatcher:
    """Matches ports by cross-section, position, width and orientation."""

    def __init__(
        self,
        position_tolerance_dbu: int = 2,
        width_tolerance: float = 0.001,
        angle_tolerance: float = 0.01,
    ) -> None:
        self.position_tolerance_dbu = position_tolerance_dbu
        self.width_tolerance = width_tolerance
        self.angle_tolerance = angle_tolerance

    def __call__(self, port1: _gdsf.Port, port2: _gdsf.Port) -> bool:
        if port1.cross_section_name != port2.cross_section_name:
            return False
        (x1, y1) = port1.center
        (x2, y2) = port2.center
        if (
            abs(x2 - x1) >= self.position_tolerance_dbu
            or abs(y2 - y1) >= self.position_tolerance_dbu
        ):
            return False
        if abs(port1.width - port2.width) > self.width_tolerance:
            return False
        angle_diff = abs(_angle_difference(port1.orientation, port2.orientation))
        return abs(angle_diff - 180) <= self.angle_tolerance


class FlexiblePortMatcher:
    """Matches ports by position and orientation, recording width mismatches."""

    def __init__(
        self,
        position_tolerance_dbu: int = 2,
        angle_tolerance: float = 0.01,
    ) -> None:
        self.position_tolerance_dbu = position_tolerance_dbu
        self.angle_tolerance = angle_tolerance

    def __call__(self, port1: _gdsf.Port, port2: _gdsf.Port) -> MatchResult:
        if port1.cross_section_name != port2.cross_section_name:
            return False
        (x1, y1) = port1.center
        (x2, y2) = port2.center
        if (
            abs(x2 - x1) >= self.position_tolerance_dbu
            or abs(y2 - y1) >= self.position_tolerance_dbu
        ):
            return False
        angle_diff = abs(_angle_difference(port1.orientation, port2.orientation))
        if abs(angle_diff - 180) > self.angle_tolerance:
            return False
        width_diff = abs(port1.width - port2.width)
        if width_diff > 0.001:
            return {"width1": port1.width, "width2": port2.width}
        return True


@mirrors(
    "gdsfactory.get_netlist.factory_namer",
    type_divergence={
        "cell": "gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell",
    },
)
def factory_namer(
    cell: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell"
        ),
    ],
) -> str:
    """A component's factory name, as gdsfactory9's.

    Args:
        cell: [type_divergence: gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell] Component cell to inspect.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.get_netlist import factory_namer

        factory_namer(gf.components.straight(length=10))
        ```
    """
    try:
        return cell.factory_name
    except (AttributeError, ValueError):
        return cell.name


@mirrors(
    "gdsfactory.get_netlist.function_namer",
    type_divergence={
        "cell": "gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell",
    },
)
def function_namer(
    cell: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell"
        ),
    ],
) -> str:
    """A component's function name, falling back to its cell name.

    Args:
        cell: [type_divergence: gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell] Component cell to inspect.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.get_netlist import function_namer

        function_namer(gf.components.straight(length=10))
        ```
    """
    try:
        return cell.function_name or cell.factory_name
    except (AttributeError, ValueError):
        return cell.name


@mirrors(
    "gdsfactory.get_netlist.cell_namer",
    type_divergence={
        "cell": "gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell",
    },
)
def cell_namer(
    cell: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell"
        ),
    ],
) -> str:
    """A component's cell name, as gdsfactory9's.

    Args:
        cell: [type_divergence: gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell] Component cell to inspect.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.get_netlist import cell_namer

        cell_namer(gf.components.straight(length=10))
        ```
    """
    return cell.name


_ERROR_BEHAVIORS = ("ignore", "warn", "error")


def _check_behavior(name: str, value: str) -> None:
    if value not in _ERROR_BEHAVIORS:
        raise ValueError(f"{name} expects one of {_ERROR_BEHAVIORS}, got {value!r}")


def _netlist_instances(
    cell: _gdsf.Component, names: Container[str]
) -> list[_gdsf.Instance]:
    """The cell's placed instances that the netlist names, in placement order."""
    insts = getattr(cell, "insts", None) or ()
    if isinstance(insts, dict):
        insts = insts.values()
    return [
        inst
        for inst in insts
        if (name := getattr(inst, "name", None)) is not None and name in names
    ]


def _handle_dangling_ports(
    placed: list[_gdsf.Instance],
    names: dict[str, str],
    nets: Sequence[dict[str, str]],
    ports: dict[str, str],
    on_dangling_port: str,
) -> None:
    """Raise or warn on instance ports in no net and not exported, as
    gdsfactory9's. A port that only abuts another without a recorded connect is
    dangling: gdsfactory10 never infers connectivity from geometry."""
    if on_dangling_port == "ignore":
        return
    import warnings

    connected: set[str] = set(ports.values())
    for net in nets:
        connected.add(net["p1"])
        connected.add(net["p2"])
    dangling = []
    for inst in placed:
        name = names.get(inst.name, inst.name)
        columns, rows, _, _ = inst.array
        if columns == rows == 1:
            for port in inst.ports:
                ref = f"{name},{port.name}"
                if ref not in connected:
                    dangling.append(ref)
            continue
        child_ports = [port.name for port in inst.cell.ports]
        for col in range(columns):
            for row in range(rows):
                for port_name in child_ports:
                    # A bare array port denotes its first element.
                    if col == row == 0 and f"{name},{port_name}" in connected:
                        continue
                    ref = f"{name}<{col}.{row}>,{port_name}"
                    if ref not in connected:
                        dangling.append(ref)
    if dangling:
        msg = f"Unconnected ports: {dangling}"
        if on_dangling_port == "error":
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=4)


def _rename_port(ref: str, names: dict[str, str]) -> str:
    inst, sep, port = ref.rpartition(",")
    if not sep:
        return ref
    if inst not in names and inst.endswith(">"):
        base, _, suffix = inst.rpartition("<")
        if base in names:
            return f"{names[base]}<{suffix},{port}"
    return f"{names.get(inst, inst)},{port}"


def _shape_netlist(
    cell: _gdsf.Component,
    netlist: _Netlist,
    *,
    on_dangling_port: str,
    instance_namer: InstanceNamer | None,
    component_namer: ComponentNamer | None,
    serialization_max_digits: int | None,
) -> _Netlist:
    """gdsfactory9's netlist post-processing over gdsfactory10's recorded circuit:
    the connectivity checks, the optional namers, and float rounding."""
    from gdsfactory.serialization import clean_value_json

    _check_behavior("on_dangling_port", on_dangling_port)
    netlist = netlist.copy()
    netlist.setdefault("nets", ())
    instances = dict(netlist.get("instances") or {})
    placed = _netlist_instances(cell, instances)

    names: dict[str, str] = {}
    if instance_namer is not None:
        for inst in placed:
            names[inst.name] = instance_namer(inst)
        for name, instance in instances.items():
            if name not in names:
                names[name] = instance_namer({"name": name, **(instance or {})})

    nets = [
        {
            **net,
            "p1": _rename_port(net["p1"], names),
            "p2": _rename_port(net["p2"], names),
        }
        for net in netlist["nets"]
    ]
    ports = {
        key: _rename_port(value, names)
        for key, value in (netlist.get("ports") or {}).items()
    }
    _handle_dangling_ports(placed, names, nets, ports, on_dangling_port)

    if component_namer is not None:
        by_name = {inst.name: inst for inst in placed}
        for name, instance in instances.items():
            if name in by_name and isinstance(instance, dict):
                instances[name] = {
                    **instance,
                    "component": component_namer(by_name[name].cell),
                }
    if names:
        instances = {names.get(key, key): value for key, value in instances.items()}
        if "placements" in netlist:
            netlist["placements"] = {
                names.get(key, key): value
                for key, value in netlist["placements"].items()
            }
        if "connections" in netlist:
            netlist["connections"] = {
                _rename_port(key, names): _rename_port(value, names)
                for key, value in netlist["connections"].items()
            }
    netlist["instances"] = instances
    netlist["nets"] = tuple(nets)
    if "ports" in netlist:
        netlist["ports"] = ports
    # Cleaning preserves the keys and shape of the netlist; only leaf values
    # and sequence representation change.
    return cast(
        _Netlist,
        clean_value_json(netlist, serialization_max_digits=serialization_max_digits),
    )


_PORT_MATCHER_REMOVED = (
    "connectivity is recorded at connect time and never inferred from coincident "
    "geometry, so there is no port matching to customize"
)
_MULTI_CONNECT_REMOVED = (
    "a port joined to several others is a legitimate shared net (electrical nets "
    "join many ports); shorts and opens are LVS's to catch"
)
_COMPONENT_NAMER_DIVERGENCE = (
    "default None keeps the factory's fully qualified name (a leaf "
    "is lossy); pass function_namer for gdsfactory's leaf"
)
_INSTANCE_NAMER_DIVERGENCE = (
    "default None keeps gdsfactory10's instance names; pass SmartNamer(function_namer) "
    "for gdsfactory's"
)
_NETLIST_NAMER_DIVERGENCE = (
    "default None keys each netlist by the cell's gdsfactory10 name"
)
_MAX_DIGITS_DIVERGENCE = (
    "default None keeps every float's digits and only cleans float noise "
    "(2.0000000000000004 is 2); pass an int to round as gdsfactory's default 3"
)


@mirrors(
    "gdsfactory.get_netlist.get_netlist",
    removed={
        "on_multi_connect": _MULTI_CONNECT_REMOVED,
        "port_matcher": _PORT_MATCHER_REMOVED,
    },
    type_divergence={
        "cell": "gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell",
        "component_namer": _COMPONENT_NAMER_DIVERGENCE,
        "instance_namer": _INSTANCE_NAMER_DIVERGENCE,
        "serialization_max_digits": _MAX_DIGITS_DIVERGENCE,
    },
    adds=("component_names",),
)
def get_netlist(
    cell: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell"
        ),
    ],
    *,
    on_multi_connect: Annotated[
        ErrorBehavior, MirrorRemoved(_MULTI_CONNECT_REMOVED)
    ] = "error",
    on_dangling_port: ErrorBehavior = "warn",
    instance_namer: Annotated[
        InstanceNamer | None, MirrorTypeDivergence(_INSTANCE_NAMER_DIVERGENCE)
    ] = None,
    component_namer: Annotated[
        ComponentNamer | None, MirrorTypeDivergence(_COMPONENT_NAMER_DIVERGENCE)
    ] = None,
    port_matcher: Annotated[
        PortMatcher | None, MirrorRemoved(_PORT_MATCHER_REMOVED)
    ] = None,
    serialization_max_digits: Annotated[
        int | None, MirrorTypeDivergence(_MAX_DIGITS_DIVERGENCE)
    ] = None,
    component_names: Annotated[str, MirrorAdded] = "fqn",
) -> _Netlist:
    """A component's netlist, from the recorded circuit, as gdsfactory9's.

    The nets are the connects recorded at build, never ports
    matched by position, so `port_matcher` is not honored. `on_multi_connect` is
    not honored either: a port joined to several others is a legitimate shared
    net, and LVS catches shorts. The dangling check runs over those nets: an
    instance port in no net and not exported is dangling (a port that only
    abuts another without a connect is dangling too).

    Instance names stay gdsfactory10's unless `instance_namer` is given, and each
    instance's `component` is the factory's fully qualified name unless
    `component_namer` is given. gdsfactory10's own `component_names` writes the fully
    qualified name (`"fqn"`, the default) or the leaf (`"leaf"`). A leaf is
    resolved against the open project, so the leaf export is
    lossy and warns with a `GdsfDivergenceWarning`. Floats keep their digits
    and lose only float noise (`2.0000000000000004` is `2`), unless
    `serialization_max_digits` rounds them as gdsfactory9's `clean_value_json`
    does (gdsfactory9's default is 3); whole floats are written as integers.

    Args:
        cell: [type_divergence: gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell] The cell to extract the netlist from.
        on_multi_connect: [removed: a port joined to several others is a legitimate shared net (electrical nets join many ports); shorts and opens are LVS's to catch] What to do when more than two ports overlap. "ignore": silently allow, "warn": allow with warning, "error": raise.
        on_dangling_port: What to do when an instance port is not connected. "ignore": silently allow, "warn": allow with warning, "error": raise.
        instance_namer: [type_divergence: default None keeps gdsfactory10's instance names; pass SmartNamer(function_namer) for gdsfactory9's] Callable to name instances.
        component_namer: [type_divergence: default None keeps the factory's fully qualified name (a leaf is lossy); pass function_namer for gdsfactory9's leaf] Callable to name components.
        port_matcher: [removed: connectivity is recorded at connect time and never inferred from coincident geometry, so there is no port matching to customize] Callable to determine if two ports are connected.
        serialization_max_digits: [type_divergence: default None keeps every float's digits and only cleans float noise (2.0000000000000004 is 2); pass an int to round as gdsfactory9's default 3] How many float digits to preserve; `None` cleans float noise only.
        component_names: [adds] `"fqn"` or `"leaf"` for each instance's `component`.

    Returns:
        A dictionary containing instances, placements, ports, and nets.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.get_netlist import get_netlist

        c = gf.components.mzi()
        nl = get_netlist(c)
        (len(nl.get("instances", {})), len(nl.get("nets", [])))
        ```
    """
    return _shape_netlist(
        cell,
        _rust_netlist(cell, component_names),
        on_dangling_port=on_dangling_port,
        instance_namer=instance_namer,
        component_namer=component_namer,
        serialization_max_digits=serialization_max_digits,
    )


def _rust_netlist(cell: _gdsf.Component, component_names: str = "fqn") -> _Netlist:
    """The recorded circuit's netlist (the Rust method, not the Python
    `Component.get_netlist` that routes here)."""
    from gdsfactory._component import _rust_get_netlist

    return _rust_get_netlist(cell, component_names=component_names)


@mirrors(
    "gdsfactory.get_netlist.get_netlist_recursive",
    removed={
        "on_multi_connect": _MULTI_CONNECT_REMOVED,
        "port_matcher": _PORT_MATCHER_REMOVED,
    },
    type_divergence={
        "cell": "gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell",
        "component_namer": _COMPONENT_NAMER_DIVERGENCE,
        "instance_namer": _INSTANCE_NAMER_DIVERGENCE,
        "netlist_namer": _NETLIST_NAMER_DIVERGENCE,
        "serialization_max_digits": _MAX_DIGITS_DIVERGENCE,
    },
)
def get_netlist_recursive(
    cell: Annotated[
        Component,
        MirrorTypeDivergence(
            "gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell"
        ),
    ],
    *,
    on_multi_connect: Annotated[
        ErrorBehavior, MirrorRemoved(_MULTI_CONNECT_REMOVED)
    ] = "error",
    on_dangling_port: ErrorBehavior = "warn",
    instance_namer: Annotated[
        InstanceNamer | None, MirrorTypeDivergence(_INSTANCE_NAMER_DIVERGENCE)
    ] = None,
    component_namer: Annotated[
        ComponentNamer | None, MirrorTypeDivergence(_COMPONENT_NAMER_DIVERGENCE)
    ] = None,
    netlist_namer: Annotated[
        NetlistNamer | None, MirrorTypeDivergence(_NETLIST_NAMER_DIVERGENCE)
    ] = None,
    port_matcher: Annotated[
        PortMatcher | None, MirrorRemoved(_PORT_MATCHER_REMOVED)
    ] = None,
    serialization_max_digits: Annotated[
        int | None, MirrorTypeDivergence(_MAX_DIGITS_DIVERGENCE)
    ] = None,
) -> dict[str, _Netlist]:
    """The netlists of a cell and its subcells, as gdsfactory9's.

    Re-modeled: gdsfactory10 has no kfactory cell walk, so each child is re-derived
    from the store by name and settings and its own netlist collected. Each
    netlist is shaped as `get_netlist`'s (checks, namers, rounding), and the
    same `instance_namer` object names every cell's instances.

    Args:
        cell: [type_divergence: gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell] The cell to extract the netlist from.
        on_multi_connect: [removed: a port joined to several others is a legitimate shared net (electrical nets join many ports); shorts and opens are LVS's to catch] What to do when more than two ports overlap. "ignore": silently allow, "warn": allow with warning, "error": raise.
        on_dangling_port: What to do when an instance port is not connected. "ignore": silently allow, "warn": allow with warning, "error": raise.
        instance_namer: [type_divergence: default None keeps gdsfactory10's instance names; pass SmartNamer(function_namer) for gdsfactory9's] Callable to name instances.
        component_namer: [type_divergence: default None keeps the factory's fully qualified name (a leaf is lossy); pass function_namer for gdsfactory9's leaf] Callable to name components in instance dicts.
        netlist_namer: [type_divergence: default None keys each netlist by the cell's gdsfactory10 name] Callable to name cells in the recursive netlist.
        port_matcher: [removed: connectivity is recorded at connect time and never inferred from coincident geometry, so there is no port matching to customize] Callable to determine if two ports are connected.
        serialization_max_digits: [type_divergence: default None keeps every float's digits and only cleans float noise (2.0000000000000004 is 2); pass an int to round as gdsfactory9's default 3] How many float digits to preserve; `None` cleans float noise only.

    Returns:
        A dictionary mapping cell names to their netlists.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.get_netlist import get_netlist_recursive

        c = gf.components.mzi()
        list(get_netlist_recursive(c).keys())
        ```
    """
    from gdsfactory._resolve import (
        _is_component_spec,
        _overrides,
        _spec_settings,
        get_component,
    )

    result: dict[str, _Netlist] = {}
    seen: set[str] = set()

    def visit(component: _gdsf.Component) -> None:
        name = component.name or component.cell_name()
        if name in seen:
            return
        seen.add(name)
        netlist = _rust_netlist(component)
        instances = netlist.get("instances", {}) if isinstance(netlist, dict) else {}
        # Only netlists with hierarchy are reported, as gdsfactory's (a leaf
        # cell's netlist says nothing).
        if instances:
            key = netlist_namer(component) if netlist_namer is not None else name
            result[key] = _shape_netlist(
                component,
                netlist,
                on_dangling_port=on_dangling_port,
                instance_namer=instance_namer,
                component_namer=component_namer,
                serialization_max_digits=serialization_max_digits,
            )
        for instance in instances.values():
            if not isinstance(instance, dict):
                continue
            child = instance.get("component")
            if not child or not _is_component_spec(child):
                continue
            try:
                values = _spec_settings(instance)
                visit(get_component(child, settings=_overrides(values), **values))
            except Exception:
                continue

    visit(cell)
    return result
