# `get_component` resolves through the store, not a PDK

!!! abstract "In one line"
    There is no active PDK. A string name is resolved against the store's
    factories — fully qualified, or unique short name.

## gdsfactory9

`get_component` reads the **active PDK**, a process-global registry activated at
import, and its spec accepts a `Component`, a factory callable, a `str` name
(resolved through the PDK's short-name search), or a settings `dict`.

## gdsfactory10

`gf.get_component(component, *args, settings=None, **kwargs)` accepts a
`Component` (returned as is), a callable (called directly, the
`@gf.cell`-decorated function included), a string name, or a dict spec: the
gdsfactory9 shape (the name under `component` or `function`, its settings under
`settings`) or a `{"kind", "definition", "params"}` cell reference. A name
**with a dot** is a fully qualified `module.qualname`; a name **without one** is
a short name resolved against the store's cell factories and must be unique —
none is an error, several is an error naming the candidates. Only factories are
resolved (a stored imported cell is not), `get_component` does not consult the
PDK, and there is no process-global activation.

## Why

gdsfactory10's PDK is a process kit (layers, cross-sections, settings), not a factory
registry; a project's factories are declared and stored per project.
A store-backed resolver keeps resolution deterministic and content-addressed.

## Porting impact

`get_component("…")` works for a project's factories by full or unique short
name, and gdsfactory9 `Component` and settings-`dict` specs still resolve. A
gdsfactory9 short name that relied on PDK search order must be rewritten, and
two same-named factories must be named fully.
