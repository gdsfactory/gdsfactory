"""gdsfactory10's mirror of gdsfactory9's ``routing/factories.py``."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from gdsfactory import _gdsf
from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    import collections.abc
    from _collections_abc import dict_items, dict_keys, dict_values
    from collections.abc import Sequence

    import gdsfactory as gf
    from gdsfactory.routing.route_bundle import Route
    from gdsfactory.typings import RoutingStrategy


__all__ = ["routing_strategies", "support_nets"]


@mirrors("gdsfactory.routing.factories.support_nets")
def support_nets(func: RoutingStrategy) -> RoutingStrategy:
    """Adapt a `ports1`/`ports2` bundle router to also accept schematic nets.

    A schematic calls a strategy as `strategy(component, nets, **settings)`;
    gdsfactory9's `from_yaml` calls it as `strategy(component, ports1=...,
    ports2=..., **settings)`. This accepts both.

    Args:
        func: Func.

    Returns:
        Result of type `RoutingStrategy`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.routing.factories import support_nets

        router = support_nets(gf.routing.route_bundle)
        callable(router)
        ```
    """

    @functools.wraps(func)
    def wrapper(
        component: _gdsf.Component,
        nets: Sequence[tuple[gf.Port, gf.Port]] | None = None,
        *,
        ports1: list[_gdsf.Port] | None = None,
        ports2: list[_gdsf.Port] | None = None,
        **kwargs: object,
    ) -> Sequence[Route]:
        if nets is not None:
            ports1 = [net[0] for net in nets]
            ports2 = [net[1] for net in nets]
        return func(component, ports1=ports1, ports2=ports2, **kwargs)

    return wrapper


def _strategies() -> dict[str, RoutingStrategy]:
    from gdsfactory.routing.route_bundle import route_bundle, route_bundle_electrical

    return {
        "route_bundle": support_nets(route_bundle),
        "route_bundle_electrical": support_nets(route_bundle_electrical),
    }


class _LazyStrategies(dict[str, "RoutingStrategy"]):
    """The routing strategies, built on first use to avoid an import cycle."""

    def _ensure(self) -> None:
        if not dict.__len__(self):
            dict.update(self, _strategies())

    def __len__(self) -> int:
        self._ensure()
        return dict.__len__(self)

    def __iter__(self) -> collections.abc.Iterator[str]:
        self._ensure()
        return dict.__iter__(self)

    def __getitem__(self, key: str) -> RoutingStrategy:
        self._ensure()
        return dict.__getitem__(self, key)

    def items(self) -> dict_items[str, RoutingStrategy]:
        self._ensure()
        return dict.items(self)

    def keys(self) -> dict_keys[str, RoutingStrategy]:
        self._ensure()
        return dict.keys(self)

    def values(self) -> dict_values[str, RoutingStrategy]:
        self._ensure()
        return dict.values(self)


routing_strategies = _LazyStrategies()
"""The routing strategies by name, as gdsfactory's `routing_strategies`."""
