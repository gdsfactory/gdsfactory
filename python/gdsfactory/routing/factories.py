"""gdsfactory10's mirror of gdsfactory9's ``routing/factories.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from gdsfactory import _gdsf

if TYPE_CHECKING:
    from gdsfactory.typings import RoutingStrategy


import functools

from gdsfactory._migration import mirrors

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
        nets: Any = None,
        *,
        ports1: list[_gdsf.Port] | None = None,
        ports2: list[_gdsf.Port] | None = None,
        **kwargs: Any,
    ) -> Any:
        if nets is not None:
            ports1 = [net[0] for net in nets]
            ports2 = [net[1] for net in nets]
        return func(component, ports1=ports1, ports2=ports2, **kwargs)

    return wrapper


def _strategies() -> dict[str, Any]:
    from gdsfactory.routing.route_bundle import route_bundle, route_bundle_electrical

    return {
        "route_bundle": support_nets(route_bundle),
        "route_bundle_electrical": support_nets(route_bundle_electrical),
    }


class _LazyStrategies(dict):
    """The routing strategies, built on first use to avoid an import cycle."""

    def _ensure(self) -> None:
        if not dict.__len__(self):
            dict.update(self, _strategies())

    def __len__(self) -> int:
        self._ensure()
        return dict.__len__(self)

    def __iter__(self) -> Any:
        self._ensure()
        return dict.__iter__(self)

    def __getitem__(self, key: str) -> Any:
        self._ensure()
        return dict.__getitem__(self, key)

    def items(self) -> Any:
        self._ensure()
        return dict.items(self)

    def keys(self) -> Any:
        self._ensure()
        return dict.keys(self)

    def values(self) -> Any:
        self._ensure()
        return dict.values(self)


routing_strategies = _LazyStrategies()
"""The routing strategies by name, as gdsfactory's `routing_strategies`."""
