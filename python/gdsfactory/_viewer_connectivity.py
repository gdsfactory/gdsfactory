"""Normalize Python PDK connectivity for the native viewer's JSON boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import TYPE_CHECKING

import gdsfactory.typings as gt

if TYPE_CHECKING:
    from gdsfactory.pdk import Technology


def viewer_connectivity(
    connectivity: bool | Mapping[str, object] | Sequence[object] | None,
) -> dict[str, object]:
    from .pdk import get_technology

    pdk = None

    def active_pdk() -> Technology:
        nonlocal pdk
        if pdk is None:
            pdk = get_technology()
        return pdk

    def layer_pair(layer: "gt.LayerSpec") -> tuple[int, int]:
        if isinstance(layer, str):
            layer = active_pdk().get_layer(layer)
        if isinstance(layer, Integral):
            layer = (int(layer), 0)
        if not isinstance(layer, (tuple, list)) or len(layer) != 2:
            raise TypeError(
                "connectivity layers need a number or a [layer, datatype] pair"
            )
        if any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for value in layer
        ):
            raise TypeError("connectivity layer and datatype must be integers")
        pair = tuple(int(value) for value in layer)
        if any(not -32768 <= value <= 32767 for value in pair):
            raise ValueError("connectivity layer and datatype must fit i16")
        return pair[0], pair[1]

    def expression(layer: "gt.LayerSpec") -> str | dict[str, object]:
        if isinstance(layer, str):
            return layer
        number, datatype = layer_pair(layer)
        return f"{number}/{datatype}"

    if connectivity is None:
        connectivity = active_pdk().connectivity
    if isinstance(connectivity, Mapping):
        if set(connectivity) - {"symbols", "rules"}:
            raise ValueError("connectivity config accepts only symbols and rules")
        symbols = connectivity.get("symbols", {})
        rules = connectivity.get("rules", ())
    else:
        pdk = active_pdk()
        symbols = {name: pdk.get_layer(name) for name, _ in pdk._layer_map().items()}
        rules = connectivity
    if not isinstance(symbols, Mapping) or any(
        not isinstance(name, str) for name in symbols
    ):
        raise TypeError("connectivity symbols must map names to layers")
    if not isinstance(rules, Sequence) or isinstance(rules, (str, bytes)):
        raise TypeError("connectivity rules must be a sequence")

    normalized = []
    for rule in rules:
        if isinstance(rule, Mapping):
            if set(rule) - {"first", "via", "second"} or not {"first", "second"} <= set(
                rule
            ):
                raise ValueError(
                    "connectivity rules require first and second, with optional via"
                )
            first, via, second = rule["first"], rule.get("via"), rule["second"]
        elif isinstance(rule, Sequence) and not isinstance(rule, (str, bytes)):
            if len(rule) == 2:
                first, second = rule
                via = None
            elif len(rule) == 3:
                first, via, second = rule
            else:
                raise ValueError(
                    "connectivity rules need two or three layer expressions"
                )
        else:
            raise TypeError("connectivity rules need two or three layer expressions")
        normalized.append(
            {
                "first": expression(first),
                "via": None if via is None else expression(via),
                "second": expression(second),
            }
        )
    return {
        "symbols": {name: list(layer_pair(layer)) for name, layer in symbols.items()},
        "rules": normalized,
    }
