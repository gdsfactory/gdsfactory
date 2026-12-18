"""Opt-in validation of scalar parameters with Annotated string metadata."""

import inspect
from collections.abc import Callable
from functools import wraps
from typing import Annotated, TypeAliasType, get_args, get_origin

from ._gdsf import _ScalarAnnotation


def _metadata(annotation: object) -> tuple[object, list[str]]:
    # Assignment aliases flatten automatically. Python's `type` aliases keep
    # their own boundary, including when refined with another Annotated.
    strings: list[str] = []
    seen: set[TypeAliasType] = set()
    while True:
        if isinstance(annotation, TypeAliasType) and annotation not in seen:
            seen.add(annotation)
            annotation = annotation.__value__
        elif get_origin(annotation) is Annotated:
            annotation, *extras = get_args(annotation)
            strings.extend(item for item in extras if isinstance(item, str))
        else:
            return annotation, strings


def validate[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Check scalar arguments against units and predicates in `Annotated`.

    For example, `Annotated[float, "um", "0 < . <= 10"]` accepts finite lengths
    in micrometres. Bare numbers already use the declared unit. A leading
    operand can be omitted: `Annotated[int, ">= 2", "% 2 == 0"]` checks both
    predicates. String metadata is strict; other metadata is ignored.

    Each string is either a unit or a predicate. A unit alone is descriptive.
    Check defaults at decoration and arguments before calling the function.
    Neither argument values nor the return value are converted.
    """
    qualified = getattr(func, "__qualname__", type(func).__qualname__)
    signature = inspect.signature(func, eval_str=True)
    checks: list[tuple[str, bool, _ScalarAnnotation, str]] = []
    for param in signature.parameters.values():
        base, metadata = _metadata(param.annotation)
        if not metadata:
            continue
        label = f"{qualified}.{param.name}"
        if (base is not int and base is not float) or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(f"{label}: expected a scalar int or float parameter")
        try:
            compiled = _ScalarAnnotation(metadata)
        except ValueError as error:
            raise ValueError(
                f"{label}: {error} in {metadata!r}. Use separate strings for units and predicates."
            ) from error
        if compiled.has_predicates():
            checks.append((param.name, base is int, compiled, ", ".join(metadata)))

    def check(arguments: dict[str, object]) -> None:
        for name, integer, compiled, description in checks:
            if name not in arguments:
                continue
            value = arguments[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or (integer and not isinstance(value, int))
            ):
                expected = "int" if integer else "float"
                raise TypeError(f"{qualified}.{name}: expected {expected}")
            # The predicate engine uses f64. Rounding a large odd integer to
            # an even one could otherwise make a parity check silently pass.
            if isinstance(value, int) and abs(value) > 2**53:
                raise ValueError(f"{qualified}.{name}: integer outside ±2**53")
            if not compiled.accepts(value):
                raise ValueError(
                    f"{qualified}.{name} = {value!r}: expected {description}"
                )

    if not checks:
        return func
    check(
        {
            p.name: p.default
            for p in signature.parameters.values()
            if p.default is not inspect.Parameter.empty
        }
    )

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        bound = signature.bind(*args, **kwargs)
        check(bound.arguments)
        return func(*args, **kwargs)

    return wrapper
