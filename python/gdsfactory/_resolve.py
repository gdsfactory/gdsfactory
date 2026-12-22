"""Spec normalization in front of the extension's resolution.

A cell or cross-section name, gdsfactory9's dict spec or a stored reference is
resolved by the extension (`_gdsf.resolve_cell_name`, `_gdsf.rehydrate`, …);
what stays here is the Python side of it — gdsfactory9's spec shapes, and
loading a short name’s lazy SDK export before comparing candidates.

"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypedDict, TypeGuard, Unpack

from gdsfactory import _gdsf
from gdsfactory._gdsf import Component
from gdsfactory._gdsf import extrude as _rust_extrude
from gdsfactory._session import _store

if TYPE_CHECKING:
    import numpy.typing as npt

    import gdsfactory.typings as gt


_PDK_HELPERS = None


def _pdk_helpers():
    global _PDK_HELPERS
    if _PDK_HELPERS is None:
        from gdsfactory.pdk import (
            _check_spec_keys,
            _resolve_factory,
            component_settings,
            get_cross_section,
        )

        _PDK_HELPERS = (
            _check_spec_keys,
            _resolve_factory,
            component_settings,
            get_cross_section,
        )
    return _PDK_HELPERS


def _resolve_cell_name(name: str) -> str:
    """Resolve against the same declarations before and after publication.

    Importing the components package alone declares no cells. Load the one
    matching category even if a project factory already has the same leaf:
    the SDK candidate may win in a build rooted in the SDK.
    """
    if "." not in name:
        components = sys.modules.get("gdsfactory.components")
        if components is None:
            from gdsfactory import components
        if name in components._EXPORTS:
            getattr(components, name)
    qualified = _gdsf.resolve_cell_name(name, process=True, record_missing=False)
    if qualified is not None:
        return qualified
    import pkgutil

    package = sys.modules.get("gdsfactory.components")
    for _finder, module_name, _ispkg in pkgutil.iter_modules(
        getattr(package, "__path__", []), "gdsfactory.components."
    ):
        try:
            importlib.import_module(module_name)
        except Exception:  # a category that cannot load is not this name
            continue
    qualified = _gdsf.resolve_cell_name(name, process=True)
    if qualified is None:
        raise ValueError(f"no cell factory named {name!r}")
    return qualified


def _resolve_cross_section_name(name: str, prefix: str | None = None) -> str:
    """The fully qualified name a cross-section `name` stands for, as the
    extension resolves it: itself
    when it has a dot, else the one cross-section factory with that leaf, the
    store's and this process's, restricted to the supplied package prefix
    or otherwise ranked in the build context; a name
    nothing matches comes back unchanged, for the caller's library fallback.

    Importing the cross-section package alone declares no presets. Load the one
    matching export before resolving so the SDK candidate is present, as it
    was when the presets were imported eagerly.
    """
    if "." not in name:
        from gdsfactory import cross_section

        if name in cross_section._EXPORTS:
            getattr(cross_section, name)
    return _gdsf.resolve_cross_section_name(name, prefix)


def _overrides(values: dict[str, object]) -> dict[str, object] | None:
    overrides = values.pop("settings", None)
    if overrides is not None and not isinstance(overrides, dict):
        raise TypeError("component settings must be a dictionary")
    return overrides


def _spec_settings(spec: dict[str, object], key: str = "settings") -> dict[str, object]:
    data = spec.get(key) or {}
    if not isinstance(data, dict):
        raise TypeError(f"{key} must be a dictionary")
    return dict(data)


def _is_component_spec(value: object) -> TypeGuard[gt.ComponentSpecOrComponent]:
    return isinstance(value, (str, dict, Component)) or callable(value)


def _spec_name(spec: dict[str, object]) -> gt.ComponentSpecOrComponent:
    name = spec.get("component") or spec.get("function")
    if name is None:
        raise ValueError(f"neither 'component' nor 'function' in {spec!r}")
    if not _is_component_spec(name):
        raise TypeError(f"invalid component specification: {name!r}")
    return name


def _definition(reference: dict[str, object]) -> str:
    name = reference["definition"]
    if not isinstance(name, str):
        raise TypeError("a component definition must be a name")
    return name


def get_component(
    component: gt.ComponentSpecOrComponent,
    *args: object,
    settings: dict[str, object] | None = None,
    **kwargs: object,
) -> _gdsf.Component:
    """Resolve a cell factory and call it, returning its `Component`.

    `component` is a callable (called with the arguments), a name — a fully
    qualified `module.qualname`, or a short name selected in the build context —
    or gdsfactory9's dict `ComponentSpec`: the name
    under `component` (or `function`) with its own settings nested under
    `settings`, which `kwargs` override and the `settings` argument overrides in
    turn. It is also gdsfactory10's own serialized reference
    `{"kind": "cell", "definition": …, "params": {…}}`, the shape a cell
    setting or a circuit records: the definition is resolved at
    the recorded parameters, with the same overrides. Resolved through the store,
    never a PDK.

    """
    if isinstance(component, Component):
        return component
    if isinstance(component, dict):
        if "definition" in component:
            return _resolve_component_reference(component, args, kwargs, settings)
        check_spec_keys, resolve_factory, component_settings, _ = _pdk_helpers()
        check_spec_keys(component, component_settings)
        name = _spec_name(component)
        merged = _spec_settings(component)
        merged.update(kwargs)
        merged.update(settings or {})
        return get_component(name, *args, settings=_overrides(merged), **merged)
    if callable(component):
        return component(*args, **kwargs)
    if not isinstance(component, str):
        raise TypeError(
            f"get_component expects a name or a callable, got {type(component).__name__}"
        )
    merged = dict(kwargs)
    merged.update(settings or {})
    return _pdk_helpers()[1](component)(*args, **merged)


_rehydrate = _gdsf.rehydrate
"""The inverse of `_param`, in the extension: a
boundary-form reference dict becomes the object it names — a cross-section
factory call, or a sub-cell — before a body runs."""


def _resolve_component_reference(
    reference: dict[str, object],
    args: tuple[object, ...] = (),
    kwargs: dict[str, object] | None = None,
    settings: dict[str, object] | None = None,
) -> _gdsf.Component:
    """A recorded cell reference resolved to its `Component`, its parameters bound.

    gdsfactory10's own serialized reference — the `{kind: cell, definition, params}` a
    cell setting or a circuit records — is what a consumer of
    settings carries; this is its public inverse, the same resolution `_rehydrate`
    performs at the build boundary. `kwargs` and `settings` override the recorded
    parameters, but only a **named** factory is re-parametrizable: an anonymous,
    content-addressed cell is its parameters, so an override, or the recorded
    params themselves, is a `ValueError` rather than a silent drop.

    """
    kind = reference.get("kind", "cell")
    if kind != "cell":
        raise ValueError(f"not a cell reference: {kind!r}")
    definition = _definition(reference)
    recorded = {
        name: _rehydrate(value)
        for name, value in _spec_settings(reference, "params").items()
    }
    overrides = dict(kwargs or {})
    overrides.update(settings or {})
    wrapper = _gdsf.factory(definition, "cell")
    if wrapper is None and "@" not in definition:
        # A named factory not imported yet: resolve and import it, as
        # `get_component` does for a name.
        wrapper = _pdk_helpers()[1](definition)
    if wrapper is not None:
        bound = dict(recorded)
        bound.update(overrides)
        return wrapper(*args, **bound)
    # An anonymous, content-addressed cell only the store holds, and its
    # parameters are its identity.
    if args or overrides or recorded:
        raise ValueError(
            f"component {definition!r} is an anonymous cell; "
            "its parameters cannot be replaced"
        )
    loaded = _store().load_component(definition)
    if loaded is None:
        raise ValueError(f"unknown component {definition!r}")
    return loaded


# --- routing -----------------------------------------------------


def _cross_section_reference(cross_section: gt.CrossSectionSpec) -> dict:
    """The reference a bound profile carries, or the built-in from its core band."""
    if isinstance(cross_section, (dict, str)):
        # gdsfactory's **dict spec**: a name plus settings, or a bare
        # `{definition, params}` reference. Every other spec goes through
        # `get_cross_section`; a dict reaching
        # `port_reference()` below was an `AttributeError` — and, in the Rust
        # resolver, an infinite recursion that segfaulted (entry 14).
        cross_section = _pdk_helpers()[3](cross_section)
    elif callable(cross_section):
        # A profile factory (or a partially applied one): call it.
        cross_section = cross_section()
    # The built-in's numbers are database units -- a reference is an identity,
    # not a coordinate -- so the extension builds it.
    return dict(cross_section.port_reference())


_resolve_cross_section = _gdsf.resolve_cross_section
"""A stored cross-section reference resolved to its profile, in the extension."""


def _as_cross_section(value: gt.CrossSectionSpec | None) -> _gdsf.CrossSection:
    """A `CrossSection`, or the spec/reference that names one, as a `CrossSection`.

    A route endpoint arrives as a boundary reference; a caller building a
    `Spine` directly may pass a `CrossSection`, a name (e.g. `"strip"`), a
    factory, or a spec dict. `None` is the built-in strip."""
    get_cross_section = _pdk_helpers()[3]
    if value is None:
        return get_cross_section("strip")
    if isinstance(value, dict) and "definition" in value:
        return _resolve_cross_section(value)
    return get_cross_section(value)


def _legacy_bands(*args: object) -> object:
    """Import the cross-section reducer on the first legacy `CrossSection`."""
    from gdsfactory.cross_section.utils import _legacy_bands as reduce

    return reduce(*args)


# Free Port construction can receive the same PDK shorthands as add_port.
_gdsf.set_cell_resolver(_resolve_cell_name)
_gdsf.set_profile_resolver(_as_cross_section)
_gdsf.set_legacy_cross_section(_legacy_bands)


def _resolve_pcell(reference: dict[str, object]) -> gt.ComponentFactory:
    """The factory a component reference names, with its recorded parameters bound.

    A reference whose parameters are not empty is a **partially applied** call —
    a router's straight built on the route's own profile, say — so they are
    bound here rather than dropped. An anonymous content-addressed cell stored
    in the session resolves to a zero-argument callable returning that cell.

    """
    import functools

    definition = _definition(reference)
    wrapper = _gdsf.factory(definition, "cell")
    if wrapper is None and "@" not in definition:
        wrapper = _pdk_helpers()[1](definition)
    if wrapper is None:
        loaded = _store().load_component(definition)
        if loaded is not None:
            return lambda _cell=loaded: _cell
        raise ValueError(f"unknown component {reference['definition']!r}")
    params = _spec_settings(reference, "params")
    if not params:
        return wrapper
    return functools.partial(
        wrapper, **{name: _rehydrate(value) for name, value in params.items()}
    )


def _cross_section_ref(
    value: _gdsf.CrossSection | dict[str, object] | None,
) -> dict[str, object] | None:
    """A profile's kind-tagged reference, from a `CrossSection` or a reference."""
    if value is None:
        return None
    return (
        _cross_section_reference(value)
        if isinstance(value, _gdsf.CrossSection)
        else value
    )


# `extrude` accepts a cross-section name as well as a `CrossSection`, as
# gdsfactory's specs do; the Rust binding takes the object.


class _ExtrudeOptions(TypedDict, total=False):
    ports: tuple[str, str] | None
    extra_ports: dict[int, tuple[str, str]] | None
    simplify: dict[int, float] | None
    insets: dict[int, tuple[float, float]] | None
    angles: tuple[float, float] | None
    exact: npt.ArrayLike | None
    band_offsets: dict[int, tuple[Sequence[float], Sequence[float]]] | None
    profiles: tuple[_gdsf.CrossSection, _gdsf.CrossSection] | None
    port_types: dict[str, str] | None


def extrude(
    component: Component,
    cross_section: gt.CrossSectionSpec,
    points: npt.ArrayLike,
    **kwargs: Unpack[_ExtrudeOptions],
) -> None:
    """gdsfactory10's `extrude`: `cross_section` is a `CrossSectionSpec`.

    A name, a factory, a profile, gdsfactory9's dict spec (`{'cross_section':
    'strip', 'settings': {...}}`) or gdsfactory10's own boundary-form reference dict.
    """
    return _rust_extrude(
        component,
        _pdk_helpers()[3](_rehydrate(cross_section)),
        points,
        **kwargs,
    )
