# A cached component is a copy, not a shared object

!!! abstract "In one line"
    A component you retrieve is a fresh copy; mutating it does not change what
    the next caller retrieves.

## gdsfactory9

A cached cell call hands back the cached cell object, so a caller's mutation —
moving a child, writing to `component.info` — persists in the cache and is seen
by later callers.

## gdsfactory10

Every resolution reads the store and builds a fresh `Component` from the stored
cell (`Component::from_cell`, `src/lib.rs`); there is no
in-process result cache (`python/gdsfactory/__init__.py`). A mutation to a retrieved
component is local and is not observed by later consumers of that store entry.

## Why

The store holds immutable artifacts,
and the builder is a caller's mutable working copy.
Returning a shared mutable object would let one caller mutate another's result.

## Porting impact

gdsfactory9 code that mutates a child it retrieved (`child.info[...] = ...`)
relies on that mutation persisting; in gdsfactory10 it must be expressed on the
parent's own build or through a new call.
