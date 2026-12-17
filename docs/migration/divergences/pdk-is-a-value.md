# Technology is a value, not a process-global registry

## gdsfactory9

A kit activates a `Pdk` and other modules query `get_active_pdk()`.

## gdsfactory10

Declare `TECH = gf.Technology(layers=LAYER)` in the kit's `tech.py`.
Importing it has no activation side effect. Use `gf.get_technology()`
inside a build and `component.tech` for the process that drew a component.

## Why

A package may supply factories without owning a process. Sharing those
factories between builds must not switch layers or reinterpret coordinates.
A store caches results for a project; it does not define the process.

## Porting impact

Remove activation calls. Re-export a kit's `TECH` to inherit its process or
use `with gf.build(tech=...):` for an explicit build. Move any grid setting
to `Technology.dbu`. Replace registry methods with decorated functions and
`gf.get_component` or `gf.get_cross_section`. See [PDKs](../../guide/pdk.md).
