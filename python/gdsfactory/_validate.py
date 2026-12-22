"""Compile scalar and container checks once, then validate bound arguments."""

import inspect
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from types import SimpleNamespace, UnionType
from typing import (
    Annotated,
    NamedTuple,
    TypeAliasType,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np
import numpy.typing as npt

from ._expr import _Expr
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


_CONTAINERS = (list, tuple, Sequence, dict, Mapping)


def _factory_metadata(hint: object, seen: frozenset[int] = frozenset()) -> bool:
    """Leave unrelated postponed annotations out of the factory schema."""
    base, strings = _metadata(hint)
    if base is int or base is float:
        return bool(strings)
    origin = get_origin(base)
    if origin not in _CONTAINERS or id(base) in seen:
        return False
    args = get_args(base)
    if origin in (dict, Mapping):
        args = args[1:]
    return bool(strings) or any(
        _factory_metadata(arg, seen | {id(base)}) for arg in args
    )


def _factory_annotation(hint: str, namespace: dict[str, object]) -> object | None:
    """Resolve postponed parameter metadata without changing unrelated factory types."""
    # A project's aliases may live in another module, e.g. dimensions.Width.
    head, bracket, _ = hint.partition("[")
    root, *attrs = head.strip().split(".")
    target = namespace.get(root)
    for attr in attrs:
        if target is None or not attr.isidentifier():
            return None
        target = getattr(target, attr, None)
    if bracket:
        if (
            target is not Annotated
            and head.strip() not in ("list", "tuple", "dict")
            and (get_origin(target) or target) not in _CONTAINERS
        ):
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
            if target is Annotated and (
                base_name in ("int", "float") or base_name in namespace
            ):
                raise
            return None
    return target if _factory_metadata(target) else None


class _Inputs(NamedTuple):
    scalars: tuple[type, ...]
    arrays: tuple[type, ...] = ()
    jax_array: bool = False


def _input_types(base: object, label: str) -> _Inputs:
    """Compile accepted scalar types and array element types separately."""
    scalars: list[type] = []
    arrays: list[type] = []
    jax_array = False
    # An explicit jax.Array annotation already implies JAX is loaded.
    # Never import it just to validate a Python or NumPy argument.
    jax_type = getattr(sys.modules.get("jax"), "Array", None)
    members = get_args(base) if get_origin(base) in (Union, UnionType) else (base,)
    for member in members:
        origin = get_origin(member)
        if member is float:
            scalars.extend((float, int, np.floating, np.integer))
        elif member is int:
            scalars.extend((int, np.integer))
        elif isinstance(member, type) and issubclass(member, (np.floating, np.integer)):
            scalars.append(member)
        elif jax_type is not None and member is jax_type:
            jax_array = True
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
                f"{label}: expected a real scalar, NumPy array or jax.Array annotation"
            )
    return _Inputs(tuple(scalars), tuple(arrays), jax_array)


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


def _check_jax(
    value: object,
    inputs: _Inputs,
    compiled: _ScalarAnnotation,
    label: str,
    description: str,
) -> bool:
    """Handle JAX inputs, including scalar tracers created after decoration."""
    jax = sys.modules.get("jax")
    if jax is None:
        return False
    traced = isinstance(value, jax.core.Tracer)
    if not traced and not isinstance(value, jax.Array):
        return False

    dtype = value.dtype
    floating = jax.dtypes.issubdtype(dtype, np.floating)
    if not floating and not jax.dtypes.issubdtype(dtype, np.integer):
        raise TypeError(f"{label}: expected a real JAX dtype, got {dtype}")
    # Check the abstract type of each tracer, but do not
    # transfer a value, convert to bool, or stage a callback into the program.
    if traced:
        if inputs.jax_array or (
            value.ndim == 0 and issubclass(dtype.type, inputs.scalars)
        ):
            return True
        raise TypeError(
            f"{label}: unexpected JAX tracer with dtype {dtype} and shape {value.shape}"
        )
    if not inputs.jax_array:
        raise TypeError(f"{label}: declare jax.Array to accept concrete JAX arrays")

    # A concrete device-to-host copy may synchronize. Widen floating formats
    # like bfloat16 for NumPy; keep integers exact until the range check.
    data = np.asarray(value)
    if floating and data.dtype.kind != "f":
        data = data.astype(np.float64)
    _check_array(data, (np.integer, np.floating), compiled, label, description)
    return True


type _Check = Callable[[object, str], None]


def _leaf_check(
    base: object, metadata: list[str], label: str, factory: bool
) -> _Check | None:
    if not metadata:
        return None
    if factory:
        if base is not int and base is not float:
            return None
        inputs = _Inputs((int,) if base is int else (float, int))
    else:
        inputs = _input_types(base, label)
    try:
        compiled = _ScalarAnnotation(metadata)
    except ValueError as error:
        raise ValueError(
            f"{label}: {error} in {metadata!r}. Use separate strings for units and predicates."
        ) from error
    if not compiled.has_predicates():
        return None
    description = ", ".join(metadata)

    def check(value: object, path: str) -> None:
        if isinstance(value, np.ndarray) and inputs.arrays:
            _check_array(value, inputs.arrays, compiled, path, description)
            return
        if isinstance(value, bool) or not isinstance(value, inputs.scalars):
            if not factory and _check_jax(value, inputs, compiled, path, description):
                return
            raise TypeError(f"{path}: unexpected input type {type(value).__name__}")
        if not factory and isinstance(value, np.generic):
            if value.dtype.kind not in "iuf" or value.dtype.itemsize > 8:
                raise TypeError(f"{path}: unsupported dtype {value.dtype}")
            value = value.item()
        if not isinstance(value, (float, int)):
            raise TypeError(f"{path}: expected a real scalar")
        # Never round an odd integer to an even one before checking parity.
        if isinstance(value, int) and abs(value) > 2**53:
            raise ValueError(f"{path}: integer outside ±2**53")
        if not compiled.accepts(value):
            raise ValueError(f"{path} = {value!r}: expected {description}")

    return check


def _compile_value(
    hint: object,
    label: str,
    factory: bool,
    inherited: tuple[str, ...] = (),
    ancestors: frozenset[int] = frozenset(),
) -> _Check | None:
    """Push outer metadata to leaves; discard branches with no predicates."""
    base, strings = _metadata(hint)
    origin = get_origin(base)
    if origin not in _CONTAINERS:
        return _leaf_check(base, [*inherited, *strings], label, factory)
    if id(base) in ancestors:
        if inherited or strings:
            raise TypeError(f"{label}: recursive validation aliases are unsupported")
        return None
    ancestors = ancestors | {id(base)}
    metadata = (*inherited, *strings)
    args = get_args(base)
    if not args:
        if metadata:
            raise TypeError(f"{label}: declare the element type for {base}")
        return None

    if origin in (dict, Mapping):
        item = _compile_value(args[1], label, factory, metadata, ancestors)
        if item is None:
            return None

        def check_mapping(value: object, path: str) -> None:
            if not isinstance(value, Mapping) or (
                origin is dict and not isinstance(value, dict)
            ):
                raise TypeError(f"{path}: expected {origin.__name__}")
            for key, element in value.items():
                item(element, f"{path}[{key!r}]")

        return check_mapping

    fixed = origin is tuple and args[-1] is not Ellipsis
    if fixed:
        positions = []
        for i, arg in enumerate(args):
            child = _compile_value(arg, f"{label}[{i}]", factory, metadata, ancestors)
            if child is not None:
                positions.append((i, child))
        if not positions:
            return None
    else:
        element_check = _compile_value(args[0], label, factory, metadata, ancestors)
        if element_check is None:
            return None

    # Factory callers can supply a list for a stored tuple. The normal
    # canonicalization step still runs after validation.
    expected = (tuple, list) if factory and origin is tuple else origin

    def check_sequence(value: object, path: str) -> None:
        if not isinstance(value, expected) or isinstance(
            value, (str, bytes, bytearray)
        ):
            raise TypeError(f"{path}: expected {origin.__name__}")
        if fixed:
            if len(value) != len(args):
                raise ValueError(
                    f"{path}: expected {len(args)} elements, got {len(value)}"
                )
            for i, check in positions:
                check(value[i], f"{path}[{i}]")
        else:
            for i, element in enumerate(value):
                element_check(element, f"{path}[{i}]")

    return check_sequence


_VALIDATOR_CACHE: dict[tuple[object, bool], _Check | None] = {}
_CACHE_MISS = object()


def _compiled_validator(annotation: object, label: str, factory: bool) -> _Check | None:
    key = (annotation, factory)
    try:
        return _VALIDATOR_CACHE[key]
    except KeyError:
        pass
    except TypeError:
        return _compile_value(annotation, label, factory)
    validator = _compile_value(annotation, label, factory)
    try:
        _VALIDATOR_CACHE[key] = validator
    except TypeError:
        pass
    return validator


def _compile_checks(
    signature: inspect.Signature, qualified: str, *, factory: bool = False
) -> tuple[inspect.Signature, Callable[[dict[str, object]], None] | None]:
    """Return concrete schema defaults and a resolver for already bound calls."""
    resolve = None
    if any(isinstance(p.default, _Expr) for p in signature.parameters.values()):
        from ._defaults import compile_defaults

        signature, resolve = compile_defaults(signature, qualified)
    checks: list[tuple[str, str, _Check]] = []
    for param in signature.parameters.values():
        annotation = param.annotation
        try:
            cached = _VALIDATOR_CACHE.get((annotation, factory), _CACHE_MISS)
        except TypeError:
            cached = _CACHE_MISS
        if cached is _CACHE_MISS:
            label = f"{qualified}.{param.name}"
            validator = _compiled_validator(annotation, label, factory)
        else:
            validator = cached
            label = None
        if validator is None:
            continue
        if label is None:
            label = f"{qualified}.{param.name}"
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            raise TypeError(f"{label}: cannot validate variadic parameters")
        checks.append((param.name, label, validator))

    def check(arguments: dict[str, object]) -> None:
        if resolve is not None:
            resolve(arguments)
        for name, label, validator in checks:
            if name in arguments:
                validator(arguments[name], label)

    if not checks and resolve is None:
        return signature, None
    for name, label, validator in checks:
        default = signature.parameters[name].default
        if default is not inspect.Parameter.empty and not isinstance(default, _Expr):
            validator(default, label)

    return signature, check


def validate[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Check scalar, container and array arguments using `Annotated` metadata.

    For example, `Annotated[float, "um", "0 < . <= 10"]` accepts finite lengths
    in micrometres. Bare numbers already use the declared unit. A leading
    operand can be omitted: `Annotated[int, ">= 2", "% 2 == 0"]` checks both
    predicates. String metadata is strict; other metadata is ignored.

    For example, `Annotated[float | np.ndarray, "um", "> 0"]` accepts a
    positive scalar or an array of positive values. Use `npt.NDArray[np.float64]`
    instead of `np.ndarray` to require a particular array dtype.

    With `Width = Annotated[float, "um", "> 0"]`, `dict[str, list[Width]]`
    checks every width, not the keys. `Annotated[list[float], "um", "> 0"]`
    is equivalent to `list[Width]`. Fixed tuples can mix different constraints.

    Declare `jax.Array` to validate concrete JAX arrays on the host. This may
    synchronize a device. Traced arguments skip value predicates; concrete
    arguments in the same call are still checked. Put `@gf.validate` outside
    `@jax.jit` to check concrete inputs on each ordinary call.

    Each string is either a unit or a predicate. A unit alone is descriptive.
    Check defaults at decoration and arguments before calling the function.
    For arrays every element must pass, in any shape. A scalar-or-array
    union accepts either form. Neither arguments nor returns are converted.
    """
    qualified = getattr(func, "__qualname__", type(func).__qualname__)
    signature = inspect.signature(func)
    # jax.jit supplies its own __signature__, so signature(eval_str=True)
    # can still contain postponed annotations. Keep that call shape and
    # resolve the hints in the wrapped function's namespace.
    if any(isinstance(p.annotation, str) for p in signature.parameters.values()):
        hints = inspect.get_annotations(func, eval_str=True)
        signature = signature.replace(
            parameters=[
                p.replace(annotation=hints.get(p.name, p.annotation))
                for p in signature.parameters.values()
            ]
        )
    concrete, check = _compile_checks(signature, qualified)
    if check is None:
        return func

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        bound = signature.bind(*args, **kwargs)
        # Containers and arrays may have been mutated since decoration.
        bound.apply_defaults()
        check(bound.arguments)
        if concrete is not signature:
            return func(*bound.args, **bound.kwargs)
        return func(*args, **kwargs)

    return wrapper
