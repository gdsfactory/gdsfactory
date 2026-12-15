"""The top-level cell of the benchmark's `compose` scenario.

`chip` places `count` references in a grid, cycling through `children` (the
demo cells' qualified names, comma-separated) and calling each child's factory
at every placement, as design code usually does. `variant` only makes the call
new: the top-level cell is a miss while its children are hits.
"""

import importlib

import gdsfactory as gf
import gdsfactory.typings as gt

PITCH = 500.0
COLUMNS = 40


def _factory(name: str) -> gt.ComponentFactory:
    module, function = name.rsplit(".", 1)
    return getattr(importlib.import_module(module), function)


def _position(index: int) -> tuple[float, float]:
    return (index % COLUMNS) * PITCH, (index // COLUMNS) * PITCH


@gf.cell
def chip(children: "str" = "", count: "int" = 1000, variant: "int" = 0) -> gf.Component:
    """`count` references to `children`, in a grid."""
    c = gf.Component("chip")
    factories = [_factory(name) for name in children.split(",")]
    for index in range(count):
        x, y = _position(index)
        c.add_ref(factories[index % len(factories)](), x, y)
    return c
