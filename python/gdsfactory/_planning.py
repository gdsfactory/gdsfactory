"""The common boundary of batch planners. No cell or materializer resolution."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gdsfactory import _gdsf

if TYPE_CHECKING:
    from typing_extensions import TypeIs

    import gdsfactory as gf

type BendArms = tuple[float, float]
type HandedBendArms = tuple[BendArms, BendArms]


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


def _number(value: object) -> TypeIs[int | float]:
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
    if _number(value):
        return length(value, key)
    warnings.warn(
        f"Ignoring incompatible {key} property; expected a number in µm", stacklevel=3
    )
    return None


def resolve_length(
    value: float | None,
    key: str,
    properties: Mapping[str, object] | None,
    *,
    prop_key: str | None = None,
    allow_zero: bool = False,
) -> float | None:
    """Use an explicit planner length if given, else fall back to ``properties``."""
    if value is not None:
        return length(value, key, allow_zero=allow_zero)
    return optional_length(properties, prop_key or key)


def _arm_pair(value: object, key: str) -> BendArms | None:
    if _number(value):
        arm = length(value, key, allow_zero=True)
        return arm, arm
    if isinstance(value, (tuple, list)) and len(value) == 2:
        first, second = value[0], value[1]
        if _number(first) and _number(second):
            return (
                length(first, key, allow_zero=True),
                length(second, key, allow_zero=True),
            )
    return None


def _parse_bend_handed(value: object, key: str) -> HandedBendArms | None:
    single = _arm_pair(value, key)
    if single is not None:
        return single, single
    if isinstance(value, (tuple, list)) and len(value) == 2:
        left = _arm_pair(value[0], key)
        right = _arm_pair(value[1], key)
        if left is not None and right is not None:
            return left, right
    if isinstance(value, Mapping) and set(value) == {"left", "right"}:
        left = _arm_pair(value["left"], key)
        right = _arm_pair(value["right"], key)
        if left is not None and right is not None:
            return left, right
    return None


def parse_bend(value: object, *, key: str = "bend") -> HandedBendArms:
    """Strictly parse a direct ``bend=`` argument into ``(left_arms, right_arms)``."""
    parsed = _parse_bend_handed(value, key)
    if parsed is None:
        raise ValueError(
            f"{key} must be a length, (entry, exit), ((l_in, l_out), (r_in, r_out)), "
            "or {'left': ..., 'right': ...} in µm"
        )
    return parsed


def resolve_bend_handed(
    bend: object, properties: Mapping[str, object] | None
) -> HandedBendArms:
    """Resolve handed 90° bend arms from explicit ``bend=`` or ``properties['bend']``."""
    if bend is not None:
        return parse_bend(bend)
    value = _property(properties, "bend")
    if value is _MISSING:
        return (0.0, 0.0), (0.0, 0.0)
    parsed = _parse_bend_handed(value, "bend")
    if parsed is not None:
        return parsed
    warnings.warn(
        "Ignoring incompatible bend property; expected a number, [entry, exit], "
        "or {'left': ..., 'right': ...} in µm",
        stacklevel=3,
    )
    return (0.0, 0.0), (0.0, 0.0)


def resolve_bend(bend: object, properties: Mapping[str, object] | None) -> BendArms:
    """Resolve a single ``(entry, exit)`` bend footprint (projecting handed arms)."""
    left, right = resolve_bend_handed(bend, properties)
    return max(left[0], right[0]), max(left[1], right[1])


def bend_arms(properties: Mapping[str, object] | None) -> BendArms:
    """Read a 90° footprint in travel order. Absence reserves no bend space."""
    return resolve_bend(None, properties)


def resolve_sbend_max_offset(
    sbend_max_offset: float | None, properties: Mapping[str, object] | None
) -> float:
    """Resolve the maximum lateral step allowed for S-bend replacement."""
    if sbend_max_offset is not None:
        return length(sbend_max_offset, "sbend_max_offset", allow_zero=True)
    value = _property(properties, "sbend")
    if value is _MISSING:
        return 0.0
    if _number(value):
        return length(value, "sbend", allow_zero=True)
    if isinstance(value, Mapping) and "max_offset" in value:
        raw = value["max_offset"]
        if _number(raw):
            return length(raw, "sbend.max_offset", allow_zero=True)
    warnings.warn(
        "Ignoring incompatible sbend property; expected a number or {'max_offset': ...} in µm",
        stacklevel=3,
    )
    return 0.0
