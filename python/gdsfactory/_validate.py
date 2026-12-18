"""Scalar checks shared with factories and NumPy checks for @gf.validate."""

import inspect
from collections.abc import Callable
from functools import wraps
from types import SimpleNamespace, UnionType
from typing import Annotated, TypeAliasType, Union, get_args, get_origin, get_type_hints

import numpy as np
import numpy.typing as npt

from ._gdsf import _ScalarAnnotation


def _metadata(annotation: object) -> tuple[object, list[str]]:
    # Assignment aliases flatten automatically. Python's `type` aliases keep
    # their own boundary, including when refined with another Annotated.
    strings: list[str] = []
    seen: set[TypeAliasType] = set()
    while True:
        if annotation is npt.NDArray:
            return annotation, strings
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


def _input_types(base: object, label: str) -> tuple[tuple[type, ...], tuple[type, ...]]:
    """Compile accepted scalar types and array element types separately."""
    scalars: list[type] = []
    arrays: list[type] = []
    members = get_args(base) if get_origin(base) in (Union, UnionType) else (base,)
    for member in members:
        origin = get_origin(member)
        if member is float:
            scalars.extend((float, int, np.floating, np.integer))
        elif member is int:
            scalars.extend((int, np.integer))
        elif isinstance(member, type) and issubclass(member, (np.floating, np.integer)):
            scalars.append(member)
        elif member is np.ndarray or member is npt.NDArray:
            arrays.extend((np.floating, np.integer))
        elif origin is np.ndarray or origin is npt.NDArray:
            # NumPy exposes NDArray as either an ndarray[shape, dtype[T]]
            # specialization or, in newer releases, a generic alias NDArray[T].
            args = get_args(member)
            if origin is npt.NDArray:
                dtype_args = args
            elif len(args) == 2 and get_origin(args[1]) is np.dtype:
                dtype_args = get_args(args[1])
            else:
                dtype_args = ()
            if len(dtype_args) != 1:
                raise TypeError(
                    f"{label}: use numpy.typing.NDArray with a numeric dtype"
                )
            dtype = get_origin(dtype_args[0]) or dtype_args[0]
            if not isinstance(dtype, type) or not issubclass(
                dtype, (np.floating, np.integer)
            ):
                raise TypeError(f"{label}: expected a real numeric NumPy dtype")
            arrays.append(dtype)
        else:
            raise TypeError(
                f"{label}: expected a real scalar or NumPy array annotation"
            )
    return tuple(scalars), tuple(arrays)


def _check_array(
    value: np.ndarray,
    types: tuple[type, ...],
    compiled: _ScalarAnnotation,
    label: str,
    description: str,
) -> None:
    if not issubclass(value.dtype.type, types) or value.dtype.kind not in "iuf":
        expected = " or ".join(t.__name__ for t in types)
        raise TypeError(f"{label}: expected {expected} elements, got {value.dtype}")
    if value.dtype.itemsize > 8 or np.ma.isMaskedArray(value):
        raise TypeError(
            f"{label}: expected an unmasked array with at most 64-bit elements"
        )
    # Never round a 64-bit integer before testing parity. Convert only the
    # validation view, not the argument passed through to the function.
    data = np.asarray(value)
    if data.size and data.dtype.kind in "iu" and data.dtype.itemsize == 8:
        if int(data.min()) < -(2**53) or int(data.max()) > 2**53:
            raise ValueError(f"{label}: integer outside ±2**53")
    # Rust needs aligned elements and strides that are multiples of their
    # element size. Ordinary sliced and transposed float64 views need no copy.
    values = np.require(data, dtype=np.float64, requirements=["A"])
    invalid = compiled.first_invalid(values)
    if invalid is not None:
        index = tuple(map(int, np.unravel_index(invalid, data.shape)))
        where = ", ".join(map(str, index)) or "()"
        raise ValueError(
            f"{label}[{where}] = {data[index].item()!r}: expected {description}"
        )


def _compile_checks(
    signature: inspect.Signature, qualified: str, *, factory: bool = False
) -> Callable[[dict[str, object]], None] | None:
    """Compile once; factories already bind calls and need no extra wrapper."""
    checks: list[
        tuple[str, tuple[type, ...], tuple[type, ...], _ScalarAnnotation, str]
    ] = []
    for param in signature.parameters.values():
        base, metadata = _metadata(param.annotation)
        if not metadata:
            continue
        if factory and base is not int and base is not float:
            # Non-scalar factory annotations may carry unrelated metadata.
            continue
        label = f"{qualified}.{param.name}"
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(f"{label}: cannot validate variadic parameters")
        if factory:
            # Factory schemas and cache keys still accept only Python scalars.
            scalars = (int,) if base is int else (float, int)
            arrays = ()
        else:
            scalars, arrays = _input_types(base, label)
        try:
            compiled = _ScalarAnnotation(metadata)
        except ValueError as error:
            raise ValueError(
                f"{label}: {error} in {metadata!r}. Use separate strings for units and predicates."
            ) from error
        if compiled.has_predicates():
            checks.append((param.name, scalars, arrays, compiled, ", ".join(metadata)))

    def check(arguments: dict[str, object]) -> None:
        for name, scalars, arrays, compiled, description in checks:
            if name not in arguments:
                continue
            value = arguments[name]
            if isinstance(value, np.ndarray) and arrays:
                _check_array(
                    value, arrays, compiled, f"{qualified}.{name}", description
                )
                continue
            if isinstance(value, bool) or not isinstance(value, scalars):
                raise TypeError(
                    f"{qualified}.{name}: unexpected input type {type(value).__name__}"
                )
            if not factory and isinstance(value, np.generic):
                if value.dtype.kind not in "iuf" or value.dtype.itemsize > 8:
                    raise TypeError(
                        f"{qualified}.{name}: unsupported dtype {value.dtype}"
                    )
                value = value.item()
            if not isinstance(value, (float, int)):
                raise TypeError(f"{qualified}.{name}: expected a real scalar")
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
    """Check scalar and NumPy array arguments against units and predicates in `Annotated`.

    For example, `Annotated[float, "um", "0 < . <= 10"]` accepts finite lengths
    in micrometres. Bare numbers already use the declared unit. A leading
    operand can be omitted: `Annotated[int, ">= 2", "% 2 == 0"]` checks both
    predicates. String metadata is strict; other metadata is ignored.

    For example, `Annotated[float | np.ndarray, "um", "> 0"]` accepts a
    positive scalar or an array of positive values. Use `npt.NDArray[np.float64]`
    instead of `np.ndarray` to require a particular array dtype.

    Each string is either a unit or a predicate. A unit alone is descriptive.
    Check defaults at decoration and arguments before calling the function.
    For arrays every element must pass, in any shape. A scalar-or-array
    union accepts either form. Neither arguments nor returns are converted.
    """
    qualified = getattr(func, "__qualname__", type(func).__qualname__)
    signature = inspect.signature(func, eval_str=True)
    check = _compile_checks(signature, qualified)
    if check is None:
        return func

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        bound = signature.bind(*args, **kwargs)
        # Array defaults may have been mutated since decoration.
        bound.apply_defaults()
        check(bound.arguments)
        return func(*args, **kwargs)

    return wrapper
