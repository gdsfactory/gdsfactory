"""Scalar parameter checks shared by factories and @gf.validate."""

import inspect
from collections.abc import Callable
from functools import wraps
from types import SimpleNamespace
from typing import Annotated, TypeAliasType, get_args, get_origin, get_type_hints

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


def _factory_annotation(hint: str, namespace: dict[str, object]) -> object | None:
    """Resolve postponed scalar metadata without changing unrelated factory types."""
    # A project's aliases may live in another module, e.g. dimensions.Width.
    head, bracket, _ = hint.partition("[")
    root, *attrs = head.strip().split(".")
    target = namespace.get(root)
    for attr in attrs:
        if target is None or not attr.isidentifier():
            return None
        target = getattr(target, attr, None)
    if bracket:
        if target is not Annotated:
            return None
        # A whole-function get_type_hints would also resolve return types
        # and parameters imported only under TYPE_CHECKING.
        try:
            target = get_type_hints(
                SimpleNamespace(__annotations__={"value": hint}),
                globalns=namespace,
                include_extras=True,
            )["value"]
        except NameError:
            # Don't silently drop broken constraints on known scalar types.
            # Non-scalar hints like Annotated[PathType, MirrorAdded] may
            # deliberately use type-only imports.
            base_name = hint.partition("[")[2].partition(",")[0].strip()
            if base_name in ("int", "float") or base_name in namespace:
                raise
            return None
    if get_origin(target) is not Annotated and not isinstance(target, TypeAliasType):
        return None
    base, strings = _metadata(target)
    return target if strings and (base is int or base is float) else None


def _compile_checks(
    signature: inspect.Signature, qualified: str, *, factory: bool = False
) -> Callable[[dict[str, object]], None] | None:
    """Compile once; factories already bind calls and need no extra wrapper."""
    checks: list[tuple[str, bool, _ScalarAnnotation, str]] = []
    for param in signature.parameters.values():
        base, metadata = _metadata(param.annotation)
        if not metadata:
            continue
        if factory and base is not int and base is not float:
            # Non-scalar factory annotations may carry unrelated metadata.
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
        return None
    check(
        {
            p.name: p.default
            for p in signature.parameters.values()
            if p.default is not inspect.Parameter.empty
        }
    )

    return check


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
    check = _compile_checks(signature, qualified)
    if check is None:
        return func

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        bound = signature.bind(*args, **kwargs)
        check(bound.arguments)
        return func(*args, **kwargs)

    return wrapper
