"""gdsfactory10's mirror of gdsfactory9's ``serialization.py``.

Re-modeled without pydantic, kfactory or orjson (the canonical param
form lives in the store; this is the value-cleaning helper gdsfactory9 exposes around it): numpy and
the stdlib only, an unknown object raises `TypeError` instead of being
orjson-dumped.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import pathlib
import re
from collections.abc import ItemsView, Iterable, KeysView, Mapping, ValuesView
from enum import Enum
from keyword import iskeyword
from typing import Annotated, Protocol, TypeGuard, overload

import numpy as np

from gdsfactory._migration import MirrorTypeDivergence, mirrors

__all__ = [
    "DEFAULT_SERIALIZATION_MAX_DIGITS",
    "NOISE_SIGNIFICANT_DIGITS",
    "clean_dict",
    "clean_value_json",
    "clean_value_name",
    "clean_value_partial",
    "complex_encoder",
    "get_hash",
    "get_string",
]

DEFAULT_SERIALIZATION_MAX_DIGITS = 3

NOISE_SIGNIFICANT_DIGITS = 12
"""The significant digits a float keeps when `serialization_max_digits` is
`None`: enough for any real value, few enough to drop float noise
(`2.0000000000000004` cleans to `2.0`)."""

_NONE_DIGITS_DIVERGENCE = (
    "also takes None: no digit rounding, only float-noise cleanup "
    f"({NOISE_SIGNIFICANT_DIGITS} significant digits), get_netlist's default"
)


class _Geometry(Protocol):
    def hash_geometry(self) -> int: ...


def _is_path(value: object) -> TypeGuard[_Geometry]:
    return type(value).__module__.startswith("gdsf") and type(value).__name__ == "Path"


class _Attribute(Protocol):
    name: str


class _Attrs(Protocol):
    __attrs_attrs__: Iterable[_Attribute]


def _is_attrs(value: object) -> TypeGuard[_Attrs]:
    return hasattr(value, "__attrs_attrs__")


class _Composition(Protocol):
    first: object
    funcs: Iterable[object]


def _is_composition(value: object) -> TypeGuard[_Composition]:
    return callable(value) and hasattr(value, "first") and hasattr(value, "funcs")


type _Json = (
    str | int | float | bool | None | list[_Json] | tuple[_Json, ...] | dict[str, _Json]
)


@overload
def _round(value: np.ndarray, digits: int | None) -> np.ndarray: ...


@overload
def _round(value: float | np.floating, digits: int | None) -> float: ...


def _round(
    value: float | np.floating | np.ndarray, digits: int | None
) -> float | np.ndarray:
    """`value` (a float or an array) rounded to `digits` decimals, or with
    only its float noise cleaned when `digits` is `None`."""
    if digits is not None:
        return np.round(value, digits)
    if isinstance(value, np.ndarray):
        return np.vectorize(lambda item: _round(item, None), otypes=[value.dtype])(
            value
        )
    number = float(value)
    if not np.isfinite(number):
        return number
    return float(f"{number:.{NOISE_SIGNIFICANT_DIGITS}g}")


@mirrors(
    "gdsfactory.serialization.complex_encoder",
    type_divergence={"digits": _NONE_DIGITS_DIVERGENCE},
)
def complex_encoder(
    obj: complex | np.complexfloating,
    digits: Annotated[
        int | None, MirrorTypeDivergence(_NONE_DIGITS_DIVERGENCE)
    ] = DEFAULT_SERIALIZATION_MAX_DIGITS,
) -> dict[str, _Json]:
    """A complex number as a `{real, imag}` dict, as gdsfactory9's.

    Args:
        obj: Obj.
        digits: [type_divergence: also takes None: no digit rounding, only float-noise cleanup (12 significant digits), get_netlist's default] Digits.

    Returns:
        Result of type `dict[str, _Json]`.

    Example:
        ```gdsf
        from gdsfactory.serialization import complex_encoder

        complex_encoder(1.2345 + 2.5j)
        ```
    """
    real_part = _round(obj.real, digits)
    imag_part = _round(obj.imag, digits)
    return {"real": real_part, "imag": imag_part}


@mirrors(
    "gdsfactory.serialization.clean_value_json",
    type_divergence={"serialization_max_digits": _NONE_DIGITS_DIVERGENCE},
)
def clean_value_json(
    value: object,
    include_module: bool = True,
    serialize_function_as_dict: bool = True,
    serialization_max_digits: Annotated[
        int | None, MirrorTypeDivergence(_NONE_DIGITS_DIVERGENCE)
    ] = DEFAULT_SERIALIZATION_MAX_DIGITS,
) -> _Json:
    """A JSON-serialisable value, as gdsfactory9's ``clean_value_json``.

    Args:
        value: object to serialize.
        include_module: include module in serialization.
        serialize_function_as_dict: serialize function as dict. False serializes as string.
        serialization_max_digits: [type_divergence: also takes None: no digit rounding, only float-noise cleanup (12 significant digits), get_netlist's default] maximum number of digits for float serialization.

    Returns:
        Result of type `_Json`.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.serialization import clean_value_json

        clean_value_json({"length": np.float64(10.0), "pts": np.array([1.2345, 2.0])})
        ```
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if serialization_max_digits is None:
            value = _round(value, None)
        if value == round(value):
            return int(value)
        return float(_round(value, serialization_max_digits))
    if isinstance(value, (complex, np.complexfloating)):
        return complex_encoder(value, serialization_max_digits)
    if isinstance(value, Enum):
        return str(value)
    if isinstance(value, np.ndarray):
        rounded = _round(value, serialization_max_digits)
        # An array cleans to a list (a list cleans to a tuple), as
        # gdsfactory's.
        return [
            clean_value_json(item, serialization_max_digits=serialization_max_digits)
            for item in rounded.tolist()
        ]
    if isinstance(value, pathlib.Path):
        return value.stem
    if (
        isinstance(value, tuple)
        and hasattr(value, "name")
        and isinstance(value.name, str)
    ):
        # A named layer, as gdsfactory's `LAYER.WG`.
        return value.name
    if _is_path(value):
        # A gdsfactory10 `Path` cleans to its geometry hash, as gdsfactory9's.
        return value.hash_geometry()
    if hasattr(value, "model_dump") and callable(value.model_dump):
        # A pydantic model, as gdsfactory's (a `None` field is dropped).
        data = value.model_dump()
        if not isinstance(data, Mapping):
            raise TypeError("model_dump must return a mapping")
        dumped = {key: item for key, item in data.items() if item is not None}
        return clean_value_json(
            dumped, serialization_max_digits=serialization_max_digits
        )
    if hasattr(value, "get_component_spec") and callable(value.get_component_spec):
        return clean_value_json(
            value.get_component_spec(),
            serialization_max_digits=serialization_max_digits,
        )
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return clean_value_json(
            value.to_dict(), serialization_max_digits=serialization_max_digits
        )
    if _is_composition(value):
        # A `toolz.compose` object, as gdsfactory's: the functions in
        # application order.
        return [
            clean_value_json(
                value.first, serialization_max_digits=serialization_max_digits
            )
        ] + [
            clean_value_json(func, serialization_max_digits=serialization_max_digits)
            for func in value.funcs
        ]
    if (
        callable(value)
        and hasattr(value, "__name__")
        and isinstance(value.__name__, str)
    ):
        if serialize_function_as_dict:
            if include_module:
                return {"function": value.__name__, "module": value.__module__}
            return {"function": value.__name__}
        return value.__name__
    if hasattr(value, "__dict__"):
        return clean_value_json(
            vars(value), serialization_max_digits=serialization_max_digits
        )
    if _is_attrs(value):
        # An attrs class, as gdsfactory's.
        return clean_value_json(
            {item.name: getattr(value, item.name) for item in value.__attrs_attrs__},
            serialization_max_digits=serialization_max_digits,
        )
    if isinstance(value, (KeysView, ValuesView, ItemsView)):
        # A dict view cleans to a tuple, as gdsfactory's.
        return clean_value_json(
            tuple(value), serialization_max_digits=serialization_max_digits
        )
    if isinstance(value, functools.partial):
        return clean_value_partial(
            value,
            include_module,
            serialize_function_as_dict,
            serialization_max_digits,
        )
    if isinstance(value, dict):
        return clean_dict(
            value.copy(), serialization_max_digits=serialization_max_digits
        )
    if isinstance(value, (list, tuple, set)):
        return tuple(
            clean_value_json(item, serialization_max_digits=serialization_max_digits)
            for item in value
        )
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    raise TypeError(f"cannot serialize {value!r}")


@mirrors(
    "gdsfactory.serialization.clean_dict",
    type_divergence={"serialization_max_digits": _NONE_DIGITS_DIVERGENCE},
)
def clean_dict(
    dictionary: Mapping[str, object],
    serialization_max_digits: Annotated[
        int | None, MirrorTypeDivergence(_NONE_DIGITS_DIVERGENCE)
    ] = DEFAULT_SERIALIZATION_MAX_DIGITS,
) -> dict[str, _Json]:
    """Every value of `dictionary` cleaned, as gdsfactory9's.

    Args:
        dictionary: Dictionary.
        serialization_max_digits: [type_divergence: also takes None: no digit rounding, only float-noise cleanup (12 significant digits), get_netlist's default] Serialization max digits.

    Returns:
        Result of type `dict[str, _Json]`.

    Example:
        ```gdsf
        from gdsfactory.serialization import clean_dict

        clean_dict({"a": 1.0, "b": 2.3456})
        ```
    """
    return {
        key: clean_value_json(value, serialization_max_digits=serialization_max_digits)
        for key, value in dictionary.items()
    }


@mirrors(
    "gdsfactory.serialization.clean_value_partial",
    type_divergence={"serialization_max_digits": _NONE_DIGITS_DIVERGENCE},
)
def clean_value_partial(
    value: functools.partial[object],
    include_module: bool = True,
    serialize_function_as_dict: bool = True,
    serialization_max_digits: Annotated[
        int | None, MirrorTypeDivergence(_NONE_DIGITS_DIVERGENCE)
    ] = DEFAULT_SERIALIZATION_MAX_DIGITS,
) -> str | dict[str, _Json]:
    """A `functools.partial` as a `{function, settings}` dict, as gdsfactory9's.

    Args:
        value: Value.
        include_module: Include module.
        serialize_function_as_dict: Serialize function as dict.
        serialization_max_digits: [type_divergence: also takes None: no digit rounding, only float-noise cleanup (12 significant digits), get_netlist's default] Serialization max digits.

    Returns:
        Result of type `str | dict[str, _Json]`.

    Example:
        ```gdsf
        from functools import partial
        import gdsfactory as gf
        from gdsfactory.serialization import clean_value_partial

        clean_value_partial(partial(gf.components.straight, length=20))
        ```
    """
    sig = inspect.signature(value.func)
    args_as_kwargs = dict(zip(sig.parameters.keys(), value.args))
    args_as_kwargs |= value.keywords
    args_as_kwargs = clean_dict(
        args_as_kwargs, serialization_max_digits=serialization_max_digits
    )

    func = value.func
    while hasattr(func, "func"):
        func = func.func
    if not hasattr(func, "__name__") or not isinstance(func.__name__, str):
        raise TypeError("a partial must wrap a named callable")
    result: dict[str, _Json] = {"function": func.__name__, "settings": args_as_kwargs}
    if include_module:
        result.update(module=func.__module__)
    if not serialize_function_as_dict:
        return func.__name__
    return result


@mirrors("gdsfactory.serialization.clean_value_name")
def clean_value_name(value: object) -> str:
    """A valid Python variable name for a value, as gdsfactory9's.

    Args:
        value: Value.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        from gdsfactory.serialization import clean_value_name

        clean_value_name("my-cell 1.5")
        ```
    """
    cleaned = str(clean_value_json(value)).replace(" ", "_")
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "", cleaned)
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"var_{cleaned}"
    if iskeyword(cleaned):
        cleaned = f"{cleaned}_var"
    return cleaned


@mirrors("gdsfactory.serialization.get_hash")
def get_hash(value: object) -> str:
    """A short hash of a value's cleaned name, as gdsfactory9's.

    Args:
        value: Value.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        from gdsfactory.serialization import get_hash

        get_hash({"length": 10, "width": 0.5})
        ```
    """
    return hashlib.md5(clean_value_name(value).encode()).hexdigest()[:8]


@mirrors("gdsfactory.serialization.get_string")
def get_string(value: object) -> str:
    """A JSON string of a value, as gdsfactory9's.

    Compact (no spaces), with no rounding (gdsfactory9's `orjson` never
    cleans); a numpy array serializes to a list and anything else falls to
    `clean_value_name`.

    Args:
        value: Value.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.serialization import get_string

        get_string({"pts": np.array([0, 1, 2])})
        ```
    """
    import numpy as np

    def default(obj: object) -> str | list[object]:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return clean_value_name(obj)

    return json.dumps(value, separators=(",", ":"), default=default)
