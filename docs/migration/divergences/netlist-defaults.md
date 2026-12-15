# Netlists keep gdsfactory10's names and exact floats

!!! abstract "In one line"
    `get_netlist` and `get_netlist_recursive` default to gdsfactory10's instance
    names, the fully qualified factory name and unrounded floats; gdsfactory9
    renames instances, writes the factory's leaf and rounds floats to 3 digits.

## gdsfactory9

`get_netlist(instance_namer=SmartNamer(function_namer),
component_namer=function_namer, serialization_max_digits=3)`: instances are
renamed after their component (`straight`, `straight2`, ...), each instance's
`component` is the factory's leaf name (`straight`), and every float in the
netlist is rounded to 3 decimals (`1.23456` becomes `1.235`).

## gdsfactory10

The same three arguments default to `None`:

- `instance_namer=None` keeps the instance names gdsfactory10's store records. Pass
  `SmartNamer(function_namer)` (or `CountedNamer(function_namer)`) for
  gdsfactory9's names.
- `component_namer=None` keeps the factory's fully qualified name
  (`gdsfactory.components.waveguides.straight.straight`). Pass
  `function_namer` for gdsfactory9's leaf.
- `serialization_max_digits=None` rounds no digits. It only cleans float
  noise: each float keeps 12 significant digits, so `0.30000000000000004` is
  `0.3` while `1.23456` stays `1.23456`. Whole floats are still written as
  integers. An integer `N` rounds to `N` decimals, as gdsfactory9's does.

## Why

The store's instance names are the names the rest of gdsfactory10 (the schematic,
the circuit file, a host) uses, so a netlist that renames them no longer
matches what the user sees. A leaf name is lossy: two PDKs can each have a
`straight`, and a leaf only resolves against one open project.
Rounding to 3 digits changes a setting such as a length of `1.23456` into
`1.235`, which then rebuilds a different cell from the netlist; only the
floating-point noise of arithmetic is worth removing.

## Porting impact

Code that compares a netlist with one from gdsfactory9, or looks instances up
by gdsfactory9's generated names, passes gdsfactory9's arguments explicitly:

```python
from gdsfactory.get_netlist import SmartNamer, function_namer, get_netlist

get_netlist(
    c,
    instance_namer=SmartNamer(function_namer),
    component_namer=function_namer,
    serialization_max_digits=3,
)
```
