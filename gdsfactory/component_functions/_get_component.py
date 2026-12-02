"""Sub-component lookup for component functions."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Mapping
from typing import Any

from gdsfactory.component import Component
from gdsfactory.pdk import get_active_pdk
from gdsfactory.typings import ComponentSpec


class ComponentFallbackWarning(UserWarning):
    """A component function fell back to a gdsfactory.components cell.

    Raised when the active PDK does not register a cell that a component
    function asked for by name.
    """


def _spec_name(component: ComponentSpec) -> str | None:
    if isinstance(component, str):
        return component
    if isinstance(component, dict):
        name = component.get("component") or component.get("function")
        return str(name).split(".")[-1] if name else None
    return None


def accepts_setting(component: ComponentSpec, setting: str) -> bool:
    """Returns True if the factory behind ``component`` takes ``setting``.

    A factory takes the setting if it has a parameter with that name or
    ``**kwargs``. Returns True when the factory can't be found or inspected, so
    that ``get_component`` reports the usual error.

    Args:
        component: Component, ComponentFactory, string or dict.
        setting: keyword argument name, e.g. ``"cross_section"``.
    """
    import gdsfactory.components

    if isinstance(component, Component):
        return True
    if callable(component):
        factory: Any = component
    else:
        pdk = get_active_pdk()
        name = _spec_name(component)
        if name is None:
            return True
        if name in pdk.cells or name in pdk.containers:
            factory = pdk.get_cell(name)
        else:
            factory = getattr(gdsfactory.components, name, None)
        if not callable(factory):
            return True
    try:
        parameters = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return True
    return setting in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


def get_component(
    component: ComponentSpec,
    /,
    settings: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Component:
    """Returns a sub-component, looked up in the active PDK.

    Component functions resolve every sub-cell through this function so that
    PDK overrides apply. If the active PDK does not register a named cell,
    this falls back to the ``gdsfactory.components`` cell of the same name and
    issues a ``ComponentFallbackWarning``.

    ``component`` is positional-only, so containers can take their own
    ``component`` setting as a keyword, e.g.
    ``get_component("array", component=pad, columns=3)``.

    Args:
        component: Component, ComponentFactory, string or dict.
        settings: settings to override.
        kwargs: settings to override.
    """
    import gdsfactory.components

    pdk = get_active_pdk()
    name = _spec_name(component)
    overrides = {**kwargs, **(settings or {})}

    if name is None or name in pdk.cells or name in pdk.containers:
        return pdk.get_component(component, settings=overrides)

    factory = getattr(gdsfactory.components, name, None)
    if not callable(factory):
        return pdk.get_component(component, settings=overrides)

    warnings.warn(
        f"{name!r} is not in PDK {pdk.name!r}. Falling back to "
        f"gdsfactory.components.{name}. Register {name!r} in the PDK cells "
        "to silence this warning.",
        ComponentFallbackWarning,
        stacklevel=2,
    )
    merged: dict[str, Any] = {}
    if isinstance(component, dict):
        merged.update(component.get("settings", {}))
    merged.update(overrides)
    return pdk.get_component(factory, settings=merged)
