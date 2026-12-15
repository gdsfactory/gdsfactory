# serialization

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

7 mirrored callable(s) · 7 with runnable examples.

## `gdsfactory.serialization.clean_dict`

```python
def clean_dict(dictionary: dict[str, Any], serialization_max_digits: Annotated[int | None, MirrorTypeDivergence(_NONE_DIGITS_DIVERGENCE)] = DEFAULT_SERIALIZATION_MAX_DIGITS) -> dict[str, Any]
```

*Source: [`python/gdsfactory/serialization.py:232`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/serialization.py#L232)*

Every value of `dictionary` cleaned, as gdsfactory9's.

Args:
    dictionary: Dictionary.
    serialization_max_digits: [type_divergence: also takes None: no digit rounding, only float-noise cleanup (12 significant digits), get_netlist's default] Serialization max digits.

Returns:
    Result of type `dict[str, Any]`.

```gdsf
from gdsfactory.serialization import clean_dict

clean_dict({"a": 1.0, "b": 2.3456})
```

## `gdsfactory.serialization.clean_value_json`

```python
def clean_value_json(value: Any, include_module: bool = True, serialize_function_as_dict: bool = True, serialization_max_digits: Annotated[int | None, MirrorTypeDivergence(_NONE_DIGITS_DIVERGENCE)] = DEFAULT_SERIALIZATION_MAX_DIGITS) -> str | int | float | dict[str, Any] | list[Any] | bool | Any | None
```

*Source: [`python/gdsfactory/serialization.py:96`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/serialization.py#L96)*

A JSON-serialisable value, as gdsfactory9's ``clean_value_json``.

Args:
    value: object to serialize.
    include_module: include module in serialization.
    serialize_function_as_dict: serialize function as dict. False serializes as string.
    serialization_max_digits: [type_divergence: also takes None: no digit rounding, only float-noise cleanup (12 significant digits), get_netlist's default] maximum number of digits for float serialization.

Returns:
    Result of type `str | int | float | dict[str, Any] | list[Any] | bool | Any | None`.

```gdsf
import numpy as np
from gdsfactory.serialization import clean_value_json

clean_value_json({"length": np.float64(10.0), "pts": np.array([1.2345, 2.0])})
```

## `gdsfactory.serialization.clean_value_name`

```python
def clean_value_name(value: Any) -> str
```

*Source: [`python/gdsfactory/serialization.py:314`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/serialization.py#L314)*

A valid Python variable name for a value, as gdsfactory9's.

Args:
    value: Value.

Returns:
    Formatted string result.

```gdsf
from gdsfactory.serialization import clean_value_name

clean_value_name("my-cell 1.5")
```

## `gdsfactory.serialization.clean_value_partial`

```python
def clean_value_partial(value: functools.partial[Any], include_module: bool = True, serialize_function_as_dict: bool = True, serialization_max_digits: Annotated[int | None, MirrorTypeDivergence(_NONE_DIGITS_DIVERGENCE)] = DEFAULT_SERIALIZATION_MAX_DIGITS) -> str | Any | dict[str, str | Any | dict[str, Any]]
```

*Source: [`python/gdsfactory/serialization.py:264`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/serialization.py#L264)*

A `functools.partial` as a `{function, settings}` dict, as gdsfactory9's.

Args:
    value: Value.
    include_module: Include module.
    serialize_function_as_dict: Serialize function as dict.
    serialization_max_digits: [type_divergence: also takes None: no digit rounding, only float-noise cleanup (12 significant digits), get_netlist's default] Serialization max digits.

Returns:
    Result of type `str | Any | dict[str, str | Any | dict[str, Any]]`.

```gdsf
from functools import partial
import gdsfactory as gf
from gdsfactory.serialization import clean_value_partial

clean_value_partial(partial(gf.components.straight, length=20))
```

## `gdsfactory.serialization.complex_encoder`

```python
def complex_encoder(obj: complex | np.complexfloating, digits: Annotated[int | None, MirrorTypeDivergence(_NONE_DIGITS_DIVERGENCE)] = DEFAULT_SERIALIZATION_MAX_DIGITS) -> dict[str, Any]
```

*Source: [`python/gdsfactory/serialization.py:65`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/serialization.py#L65)*

A complex number as a `{real, imag}` dict, as gdsfactory9's.

Args:
    obj: Obj.
    digits: [type_divergence: also takes None: no digit rounding, only float-noise cleanup (12 significant digits), get_netlist's default] Digits.

Returns:
    Result of type `dict[str, Any]`.

```gdsf
from gdsfactory.serialization import complex_encoder

complex_encoder(1.2345 + 2.5j)
```

## `gdsfactory.serialization.get_hash`

```python
def get_hash(value: Any) -> str
```

*Source: [`python/gdsfactory/serialization.py:340`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/serialization.py#L340)*

A short hash of a value's cleaned name, as gdsfactory9's.

Args:
    value: Value.

Returns:
    Formatted string result.

```gdsf
from gdsfactory.serialization import get_hash

get_hash({"length": 10, "width": 0.5})
```

## `gdsfactory.serialization.get_string`

```python
def get_string(value: Any) -> str
```

*Source: [`python/gdsfactory/serialization.py:360`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/serialization.py#L360)*

A JSON string of a value, as gdsfactory9's.

Compact (no spaces), with no rounding (gdsfactory9's `orjson` never
cleans); a numpy array serializes to a list and anything else falls to
`clean_value_name`.

Args:
    value: Value.

Returns:
    Formatted string result.

```gdsf
import numpy as np
from gdsfactory.serialization import get_string

get_string({"pts": np.array([0, 1, 2])})
```
