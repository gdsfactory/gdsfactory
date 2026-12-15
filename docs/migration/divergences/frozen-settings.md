# `settings` is read-only; GDS metadata is a separate boundary

!!! abstract "In one line"
    Reading `settings` works; assigning to it raises. `info` and ports
    round-trip through GDS; `settings` are written but not read back.

## gdsfactory9

`component.settings` and `component.info` are both mutable dict-like objects,
and `settings` can be serialized into GDS metadata.

## gdsfactory10

`settings` is a frozen, read-only view of the canonical parameters that created
the component — writing raises. `info` is a live dict-like view of the
component's derived metadata. Both are written to GDS in KLayout's
`$$$CONTEXT_INFO$$$` convention, as are the ports:
`info` and ports come from the stored cell, and `settings` are supplied by the
writer — the Python `write_gds` takes them from each component, while a plain
store export writes none, since the store keeps no settings (they are a view of
the artifact's params, not stored fields).

## Why

The settings are the inputs that keyed the immutable artifact, so a mutable
copy could disagree with it; `info` is a derived result, so it is stored with
the result, not re-derived on a cache hit.

## Porting impact

Reading `component.settings` and `component.info[...]` works as in gdsfactory9;
assigning to `settings` is an error; change a parameter by making a new call.
`info` and ports round-trip through a GDS file. `settings` do **not**
round-trip: `write_gds` writes them, but `read_gds`/`import_gds` do not restore
them into `Component.settings`, and the store keeps none.
