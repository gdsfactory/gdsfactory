# A PDK is a value, not a process-global registry

!!! abstract "In one line"
    There is no `PDK.activate()`. A `Pdk` is a value a project holds, and its
    cells and cross-sections are views over the store.

## gdsfactory9

A `Pdk` is activated on a process-global registry (`PDK.activate()` /
`get_active_pdk()`), and code resolves layers, cross-sections and cells through
whatever PDK happens to be active.

## gdsfactory10

A `Pdk` is a value a project holds; `activate()` is a warning no-op and there is
no registry.
Its `cells` and `cross_sections` are `Mapping`s over the store, filtered by the
PDK's `prefix` (stated explicitly), so they cannot go stale, and names resolve
in the build's project, not through a global.

## Why

Two PDKs must be able to live in one process (a port and the generic kit), and a
cached registry drifts from the store a host lists, `get_cell` reads and
`.pic.yml` resolution uses.

## Porting impact

A foundry package's `PDK.activate()` at import does nothing here; its
`PDK.cells`/`PDK.cross_sections` work but answer from the store, so a cell is
visible once its module is declared. A port spells the prefix
(`Pdk(prefix="cspdk.si220")`) rather than relying on a name.
