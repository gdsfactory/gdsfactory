"""Sub-component lookup for component functions."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from functools import partial
from inspect import signature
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


def _sets_radial_offset(bend: ComponentSpec) -> bool:
    """Whether a partial or dict spec sets a nonzero radial_offset."""
    if isinstance(bend, partial):
        return bool(bend.keywords.get("radial_offset")) or _sets_radial_offset(
            bend.func
        )
    if isinstance(bend, dict):
        return bool(bend.get("settings", {}).get("radial_offset"))
    return False


def without_radial_offset(bend: ComponentSpec) -> ComponentSpec:
    """Returns the bend spec with ``radial_offset=0`` if its factory takes it.

    Coupling bends use it so that a radial offset, from ``Pdk.bend_radial_offsets``
    or set in the spec, doesn't change the drawn coupling gap. Specs without an
    offset are returned unchanged when the PDK sets no default offsets.
    """
    import gdsfactory.components

    pdk = get_active_pdk()
    if isinstance(bend, Component):
        return bend
    if not pdk.bend_radial_offsets and not _sets_radial_offset(bend):
        return bend
    name = _spec_name(bend)
    if name is None:
        factory = bend
    else:
        factory = pdk.cells.get(name) or getattr(gdsfactory.components, name, None)
    try:
        if (
            not callable(factory)
            or "radial_offset" not in signature(factory).parameters
        ):
            return bend
    except (TypeError, ValueError):
        return bend
    if isinstance(bend, str):
        return {"component": bend, "settings": {"radial_offset": 0}}
    if isinstance(bend, dict):
        settings = {**bend.get("settings", {}), "radial_offset": 0}
        return {**bend, "settings": settings}
    return partial(bend, radial_offset=0)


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
