# A PDK's models are declarations, not a dict

!!! abstract "In one line"
    There is no `Pdk.models`. A model is a `@gf.model` declaration the scanner
    finds in the source, and a port must decorate every model name it answers.

## gdsfactory9

A PDK registers its compact models in `Pdk.models` (a `dict[str, Callable]`), and
gdsfactory9 has more than one way to attach a model to a cell (`sax_model_for`, a
`model_for`/`metadata_for` shape, symbol metadata).

## gdsfactory10

A model is a `@gf.model(engine=…)` declaration:
`gdsf-scan` finds it in the source, a host lists it, and `cells=[…]`,
`ports={…}` and `symbol=…` on the decorator carry the cell link and the symbol.
There is no `Pdk.models` field and no registry.

## Why

Discovery from source is one place to look and keeps the model co-located with
the code that defines it; a PDK is a value a project holds,
not a process registry of callables.

## Porting impact

A port must **decorate** every public model name it answers, or a host cannot
see the model — the dispatch dict is not registration. Map the three gdsfactory9
ways onto the one form: `PDK.models` → the declarations; `model_for` /
`sax_model_for` → `cells=[…]` on `@gf.model` (`@gf.model_for` is deferred);
`metadata_for` → `symbol=`/`cells=`/`ports=` where gdsfactory10 expresses it, dropped
otherwise. A model selected by something other than its name (a band, from the
cross-section) delegates to a **single** declaration per leaf, since the resolver
matches a leaf and two matches is no match.
