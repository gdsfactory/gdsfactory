# get_netlist

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

5 mirrored callable(s) · 5 with runnable examples.

## `gdsfactory.get_netlist.cell_namer`

```python
def cell_namer(cell: Annotated[Component, MirrorTypeDivergence("gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell")]) -> str
```

*Source: [`python/gdsfactory/get_netlist.py:358`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/get_netlist.py#L358)*

A component's cell name, as gdsfactory9's.

Args:
    cell: [type_divergence: gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell] Component cell to inspect.

Returns:
    Formatted string result.

!!! note "Argument dispositions"
    - **Type divergence (review):** `cell` (gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell)

```gdsf
import gdsfactory as gf
from gdsfactory.get_netlist import cell_namer

cell_namer(gf.components.straight(length=10))
```

## `gdsfactory.get_netlist.factory_namer`

```python
def factory_namer(cell: Annotated[Component, MirrorTypeDivergence("gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell")]) -> str
```

*Source: [`python/gdsfactory/get_netlist.py:296`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/get_netlist.py#L296)*

A component's factory name, as gdsfactory9's.

Args:
    cell: [type_divergence: gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell] Component cell to inspect.

Returns:
    Formatted string result.

!!! note "Argument dispositions"
    - **Type divergence (review):** `cell` (gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell)

```gdsf
import gdsfactory as gf
from gdsfactory.get_netlist import factory_namer

factory_namer(gf.components.straight(length=10))
```

## `gdsfactory.get_netlist.function_namer`

```python
def function_namer(cell: Annotated[Component, MirrorTypeDivergence("gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell")]) -> str
```

*Source: [`python/gdsfactory/get_netlist.py:327`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/get_netlist.py#L327)*

A component's function name, falling back to its cell name.

Args:
    cell: [type_divergence: gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell] Component cell to inspect.

Returns:
    Formatted string result.

!!! note "Argument dispositions"
    - **Type divergence (review):** `cell` (gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell)

```gdsf
import gdsfactory as gf
from gdsfactory.get_netlist import function_namer

function_namer(gf.components.straight(length=10))
```

## `gdsfactory.get_netlist.get_netlist`

```python
def get_netlist(cell: Annotated[Component, MirrorTypeDivergence("gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell")], *, on_multi_connect: Annotated[ErrorBehavior, MirrorRemoved(_MULTI_CONNECT_REMOVED)] = 'error', on_dangling_port: ErrorBehavior = 'warn', instance_namer: Annotated[InstanceNamer | None, MirrorTypeDivergence(_INSTANCE_NAMER_DIVERGENCE)] = None, component_namer: Annotated[ComponentNamer | None, MirrorTypeDivergence(_COMPONENT_NAMER_DIVERGENCE)] = None, port_matcher: Annotated[PortMatcher | None, MirrorRemoved(_PORT_MATCHER_REMOVED)] = None, serialization_max_digits: Annotated[int | None, MirrorTypeDivergence(_MAX_DIGITS_DIVERGENCE)] = None, component_names: Annotated[str, MirrorAdded] = 'fqn') -> dict[str, Any]
```

*Source: [`python/gdsfactory/get_netlist.py:517`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/get_netlist.py#L517)*

A component's netlist, from the recorded circuit, as gdsfactory9's.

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

!!! note "Argument dispositions"
    - **gdsfactory10 additions:** `component_names`

```gdsf
import gdsfactory as gf
from gdsfactory.get_netlist import get_netlist

c = gf.components.mzi()
nl = get_netlist(c)
(len(nl.get("instances", {})), len(nl.get("nets", [])))
```

## `gdsfactory.get_netlist.get_netlist_recursive`

```python
def get_netlist_recursive(cell: Annotated[Component, MirrorTypeDivergence("gdsfactory10 uses Component instead of gdsfactory9's kfactory KCell/DKCell/ProtoTKCell")], *, on_multi_connect: Annotated[ErrorBehavior, MirrorRemoved(_MULTI_CONNECT_REMOVED)] = 'error', on_dangling_port: ErrorBehavior = 'warn', instance_namer: Annotated[InstanceNamer | None, MirrorTypeDivergence(_INSTANCE_NAMER_DIVERGENCE)] = None, component_namer: Annotated[ComponentNamer | None, MirrorTypeDivergence(_COMPONENT_NAMER_DIVERGENCE)] = None, netlist_namer: Annotated[NetlistNamer | None, MirrorTypeDivergence(_NETLIST_NAMER_DIVERGENCE)] = None, port_matcher: Annotated[PortMatcher | None, MirrorRemoved(_PORT_MATCHER_REMOVED)] = None, serialization_max_digits: Annotated[int | None, MirrorTypeDivergence(_MAX_DIGITS_DIVERGENCE)] = None) -> dict[str, Any]
```

*Source: [`python/gdsfactory/get_netlist.py:599`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/get_netlist.py#L599)*

The netlists of a cell and its subcells, as gdsfactory9's.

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

```gdsf
import gdsfactory as gf
from gdsfactory.get_netlist import get_netlist_recursive

c = gf.components.mzi()
list(get_netlist_recursive(c).keys())
```
