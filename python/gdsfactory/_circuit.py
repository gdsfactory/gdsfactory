"""A component's circuit: reading, realizing and exporting it, and checking a
layout's ports against its symbol.

"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import os
import sys
from collections.abc import Callable

from gdsfactory import _gdsf, _session
from gdsfactory._gdsf import Component, module_of
from gdsfactory._gdsf import (
    validate_layout_vs_symbol_port_order as _validate_layout_vs_symbol_port_order,
)
from gdsfactory._session import _store


def validate_layout_vs_symbol_port_order(
    component: Component | Callable[[], Component], symbol: str | None = None
) -> None:
    """Raise if a layout's ports are not in its declared symbol's order.

    `component` is a realized `Component` or a `@cell` factory. The symbol is
    the factory's declared `symbol=` name, or an explicit `symbol`. Both must
    have exactly the same port names, including electrical contacts. Each port
    must land on the same edge and in the same clockwise order in both.
    Missing/extra anchors fail, even when no names overlap; two portless
    interfaces match. There is no partial-interface mode.

    This is the check a PDK's test suite runs over its cells: a layout is
    authored geometry and its symbol is drawn by hand, so nothing else keeps
    the two numbers in step.
    """
    factory = None
    if not isinstance(component, Component) and callable(component):
        factory = component
        component = component()
    if symbol is None:
        symbol = getattr(factory, "symbol", None)
        if symbol is None:
            wrapper = _gdsf.factory(getattr(component, "factory_name", ""), "cell")
            symbol = getattr(wrapper, "symbol", None)
    if symbol is None:
        raise ValueError(
            "validate_layout_vs_symbol_port_order: no symbol declared; "
            "pass symbol=... or decorate the cell with symbol=..."
        )
    # A path-valued `symbol=` is project-authored artwork beside the package,
    # not a bundled name; read it and hand the validator the
    # SVG source.
    #
    svg = None
    if symbol.endswith(".svg") and _session._PROJECT_ROOT is not None:
        definition = getattr(component, "factory_name", "") or ""
        path = os.path.join(_session._PROJECT_ROOT, definition.split(".", 1)[0], symbol)
        try:
            with open(path, encoding="utf-8") as handle:
                svg = handle.read()
        except OSError as error:
            raise ValueError(
                f"cannot read the symbol {symbol!r} at {path}: {error}"
            ) from error
    _validate_layout_vs_symbol_port_order(component, symbol, svg)


def get_kfnetlist(component: _gdsf.Component) -> dict[str, object]:
    """The kfnetlist structural netlist for a component's circuit, as a dict.

    Flat: `instances` (a `{kcl, component, settings, array}` map), `nets` (a
    list of member lists) and `ports`. The gdsfactory9 `.pic.yml` form is
    `Component.get_netlist()`; `Component.write_netlist` writes the YAML.
    """
    return component.get_kfnetlist()


def get_dschematic(component: _gdsf.Component) -> dict[str, object]:
    """The kfactory `Schematic`/`DSchematic` for a component's circuit, as a
    dict.

    Flat: `instances`, `placements` (microns), `Connection` `nets` and `Ref`
    `ports`. `Component.write_dschematic` writes the YAML.
    """
    return component.get_dschematic()


def read_circuit(name: str) -> _gdsf.Circuit:
    """Read a project circuit file into a `Circuit`.

    Its file is `<project root>/<name>.json`. `get_netlist`,
    `get_kfnetlist` and `get_dschematic` project the **file** (its authored
    routes and all) rather than a component's recorded circuit;
    `write_netlist` / `write_dschematic` write the YAML.
    """
    if _session._PROJECT_ROOT is None:
        raise RuntimeError("open a store before reading a circuit")
    return _store().read_circuit(_session._PROJECT_ROOT, name)


def realize_circuit(name: str) -> Component:
    """Realize a project circuit into a component, for a pcell to return.

    The circuit's file is `<project root>/<name>.json`; every instance it
    places must already be realized in the store. Each instance's module is
    imported first, so the process knows its definitions' current revisions —
    composing validates recorded inputs.
    """
    if _session._PROJECT_ROOT is None:
        raise RuntimeError("open a store before realizing a circuit")
    if _session._PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _session._PROJECT_ROOT)
    session = _store()
    for definition in session.circuit_instances(_session._PROJECT_ROOT, name):
        module = module_of(definition)
        if module:
            importlib.import_module(module)
    from gdsfactory._context import compose_context

    return session.compose_circuit(
        _session._PROJECT_ROOT, name, compose_context(_session._PROJECT_ROOT)
    )


_rust_circuit_get_netlist = _gdsf.Circuit.get_netlist


def _circuit_get_netlist(self: _gdsf.Circuit) -> dict[str, object]:
    """The circuit file's `.pic.yml` netlist,
    with gdsfactory9's always-present `nets`, as `Component.get_netlist()`."""
    netlist = _rust_circuit_get_netlist(self)
    netlist.setdefault("nets", ())
    return netlist


_gdsf.Circuit.get_netlist = _circuit_get_netlist
