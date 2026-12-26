"""The common boundary of batch planners. No cell or materializer resolution."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gdsfactory import _gdsf

if TYPE_CHECKING:
    import gdsfactory as gf


@dataclass(frozen=True, slots=True)
class ErrorSpine:
    """One failed connection. Retry its ports; there is no path to draw."""

    start: gf.Port
    end: gf.Port
    message: str


class NoRoute(ValueError):
    """An infeasible search, as distinct from an invalid planner argument."""


def pairs_list(
    pairs: Sequence[tuple[gf.Port, gf.Port]],
) -> list[tuple[gf.Port, gf.Port]]:
    """Check every pair before starting the first search. Never resolve pins."""
    result = []
    for index, pair in enumerate(pairs):
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or not all(isinstance(port, _gdsf.Port) for port in pair)
        ):
            raise TypeError(f"pairs[{index}] must be a pair of ports")
        result.append((pair[0], pair[1]))
    return result


def _number(value: object) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool)


def length(value: float, key: str, *, allow_zero: bool = False) -> float:
    """A planner length in µm, snapped once on the active project grid."""
    if not _number(value) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be a finite non-negative length in µm")
    grid = _gdsf.dbu()
    dbu = math.floor(value / grid + 0.5)
    if dbu > 2**31 - 1:
        raise ValueError(f"{key} exceeds the layout grid")
    if not allow_zero and not dbu:
        raise ValueError(f"{key} must be positive on the layout grid")
    return dbu * grid


def _property(properties: Mapping[str, object] | None, key: str) -> object:
    if properties is None:
        return _MISSING
    if not isinstance(properties, Mapping):
        raise TypeError("properties must be a mapping, e.g. mat.properties")
    return properties.get(key, _MISSING)


_MISSING = object()


def optional_length(properties: Mapping[str, object] | None, key: str) -> float | None:
    """Read an optional allowance once per batch, not once per lane."""
    value = _property(properties, key)
    if value is _MISSING:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return length(value, key)
    warnings.warn(
        f"Ignoring incompatible {key} property; expected a number in µm", stacklevel=3
    )
    return None


def bend_arms(properties: Mapping[str, object] | None) -> tuple[float, float]:
    """Read a 90° footprint in travel order. Absence reserves no bend space."""
    value = _property(properties, "bend")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        arm = length(value, "bend", allow_zero=True)
        return arm, arm
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(map(_number, value))
    ):
        return length(value[0], "bend", allow_zero=True), length(
            value[1], "bend", allow_zero=True
        )
    if value is not _MISSING:
        warnings.warn(
            "Ignoring incompatible bend property; expected a number or [entry, exit] in µm",
            stacklevel=3,
        )
    return 0.0, 0.0
