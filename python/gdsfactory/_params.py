"""A factory's parameters at the boundary.

The declared schema a decorator records (`_param_specs`), the
boundary form a reference argument travels in (`_param`), and the defaults that
are factory calls held unresolved until the call (`_Default`).

"""

from __future__ import annotations

import functools
import inspect
import sys
import typing as _typing
from collections.abc import Callable
from types import FunctionType
from typing import TYPE_CHECKING, overload

from gdsfactory import _gdsf, kdb
from gdsfactory._gdsf import Component, CrossSection
from gdsfactory._session import _store
from gdsfactory._validate import _factory_annotation
from gdsfactory.cross_section import CrossSectionSpec as _CrossSectionSpec
from gdsfactory.typings import LayerSpec as _LayerSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

_PRIMITIVES = frozenset((int, float, str, bool))
_SERIALIZED_KINDS = frozenset(("map", "sequence", "any"))
_NO_DEFAULT = object()
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_KIND_OTHER = 0
_KIND_SEQUENCE = 1
_KIND_MAP = 2
_KIND_FLOAT = 3
_KIND_INT = 4
_KIND_BY_NAME = {
    "sequence": _KIND_SEQUENCE,
    "map": _KIND_MAP,
    "float": _KIND_FLOAT,
    "int": _KIND_INT,
}


class _ArgumentPlan:
    __slots__ = (
        "names",
        "npos",
        "posonly_count",
        "bind_defaults",
        "kinds",
        "defaults",
        "sequences",
    )

    def __init__(
        self,
        names: tuple[str, ...],
        npos: int,
        posonly_count: int,
        bind_defaults: tuple[object, ...],
        kinds: tuple[int, ...],
        defaults: tuple[object, ...],
        sequences: tuple[tuple[int, tuple[int, ...]] | None, ...],
    ) -> None:
        self.names = names
        self.npos = npos
        self.posonly_count = posonly_count
        self.bind_defaults = bind_defaults
        self.kinds = kinds
        self.defaults = defaults
        self.sequences = sequences


def _argument_plan(
    signature: inspect.Signature, param_specs: Sequence[tuple[str, str, bool, object]]
) -> _ArgumentPlan:
    """Precompute binding and canonicalization metadata for one factory signature."""
    parameters = signature.parameters.values()
    names = tuple(p.name for p in parameters)
    specs = {spec[0]: spec for spec in param_specs}
    empty = inspect.Parameter.empty
    posonly = inspect.Parameter.POSITIONAL_ONLY
    pos_or_kw = inspect.Parameter.POSITIONAL_OR_KEYWORD
    npos = 0
    posonly_count = 0
    bind_defaults = []
    kinds = []
    defaults = []
    sequences = []
    for parameter in parameters:
        if parameter.kind is posonly:
            posonly_count += 1
            npos += 1
        elif parameter.kind is pos_or_kw:
            npos += 1
        default = parameter.default
        bind_defaults.append(_NO_DEFAULT if default is empty else default)
        spec = specs.get(parameter.name)
        if spec is None:
            kinds.append(_KIND_OTHER)
            defaults.append(None)
            sequences.append(None)
            continue
        kind = _KIND_BY_NAME.get(spec[1], _KIND_OTHER)
        kinds.append(kind)
        spec_default = spec[3]
        defaults.append(spec_default)
        if kind is _KIND_SEQUENCE and isinstance(spec_default, tuple):
            positions = tuple(
                index
                for index, item in enumerate(spec_default)
                if isinstance(item, float)
            )
            sequences.append((len(spec_default), positions))
        else:
            sequences.append(None)
    return _ArgumentPlan(
        names,
        npos,
        posonly_count,
        tuple(bind_defaults),
        tuple(kinds),
        tuple(defaults),
        tuple(sequences),
    )


def _default_arguments(plan: _ArgumentPlan) -> dict[str, object] | None:
    if any(default is _NO_DEFAULT for default in plan.bind_defaults):
        return None
    return dict(zip(plan.names, plan.bind_defaults))


def _bind_fast(
    plan: _ArgumentPlan, args: tuple[object, ...], kwargs: dict[str, object]
) -> dict[str, object] | None:
    """Bind a call whose arguments fit the signature directly.

    Anything the signature would reject returns `None` so `Signature.bind`
    raises its own error.
    """
    nargs = len(args)
    if nargs > plan.npos:
        return None
    names = plan.names
    length = len(names)
    arguments: dict[str, object] = {}
    for index in range(nargs):
        arguments[names[index]] = args[index]
    defaults = plan.bind_defaults
    if kwargs:
        used = 0
        posonly = plan.posonly_count
        for index in range(nargs, length):
            name = names[index]
            if index >= posonly and name in kwargs:
                arguments[name] = kwargs[name]
                used += 1
            else:
                default = defaults[index]
                if default is _NO_DEFAULT:
                    return None
                arguments[name] = default
        if used != len(kwargs):
            return None
    else:
        for index in range(nargs, length):
            default = defaults[index]
            if default is _NO_DEFAULT:
                return None
            arguments[names[index]] = default
    return arguments


def _canonicalize_ordered(arguments: dict[str, object], plan: _ArgumentPlan) -> None:
    """`_canonical_arguments` for a complete argument map in signature order."""
    kinds = plan.kinds
    sequences = plan.sequences
    for (name, value), kind, sequence in zip(arguments.items(), kinds, sequences):
        value_type = type(value)
        if value_type is int:
            if not _INT64_MIN <= value <= _INT64_MAX:
                raise OverflowError(
                    f"{name}={value} does not fit a 64-bit integer parameter"
                )
            if kind is _KIND_FLOAT:
                arguments[name] = float(value)
            elif kind is _KIND_SEQUENCE:
                raise TypeError(
                    f"{name} is a tuple parameter, e.g. (0.1, 0.2); got int"
                )
            elif kind is _KIND_MAP:
                raise TypeError(f"{name} is a mapping parameter; got int")
            continue
        if value_type is float:
            if kind is _KIND_INT:
                if value.is_integer() and abs(value) < 9.0e15:
                    arguments[name] = int(value)
            elif kind is _KIND_SEQUENCE:
                raise TypeError(
                    f"{name} is a tuple parameter, e.g. (0.1, 0.2); got float"
                )
            elif kind is _KIND_MAP:
                raise TypeError(f"{name} is a mapping parameter; got float")
            continue
        if value is None:
            continue
        if value_type is bool or value_type is str:
            if kind is _KIND_SEQUENCE:
                raise TypeError(
                    f"{name} is a tuple parameter, e.g. (0.1, 0.2); got {value_type.__name__}"
                )
            if kind is _KIND_MAP:
                raise TypeError(
                    f"{name} is a mapping parameter; got {value_type.__name__}"
                )
            continue
        if isinstance(value, int) and not isinstance(value, bool):
            if not _INT64_MIN <= value <= _INT64_MAX:
                raise OverflowError(
                    f"{name}={value} does not fit a 64-bit integer parameter"
                )
            if kind is _KIND_FLOAT:
                arguments[name] = float(value)
            elif kind is _KIND_SEQUENCE:
                _check_sequence_units(value)
                raise TypeError(
                    f"{name} is a tuple parameter, e.g. (0.1, 0.2); got {value_type.__name__}"
                )
            elif kind is _KIND_MAP:
                raise TypeError(
                    f"{name} is a mapping parameter; got {value_type.__name__}"
                )
            continue
        if isinstance(value, float):
            if kind is _KIND_INT and value.is_integer() and abs(value) < 9.0e15:
                arguments[name] = int(value)
            elif kind is _KIND_SEQUENCE:
                raise TypeError(
                    f"{name} is a tuple parameter, e.g. (0.1, 0.2); got {value_type.__name__}"
                )
            elif kind is _KIND_MAP:
                raise TypeError(
                    f"{name} is a mapping parameter; got {value_type.__name__}"
                )
            continue
        if kind is _KIND_SEQUENCE:
            _check_sequence_units(value)
            if isinstance(value, list):
                value = tuple(value)
            elif not isinstance(value, tuple):
                raise TypeError(
                    f"{name} is a tuple parameter, e.g. (0.1, 0.2); got {value_type.__name__}"
                )
            if sequence is not None:
                sequence_length, positions = sequence
                if positions and len(value) == sequence_length:
                    items = list(value)
                    changed = False
                    for index in positions:
                        item = items[index]
                        if type(item) is int or (
                            isinstance(item, int) and not isinstance(item, bool)
                        ):
                            items[index] = float(item)
                            changed = True
                    if changed:
                        value = tuple(items)
            arguments[name] = value
        elif kind is _KIND_MAP and not isinstance(value, dict):
            raise TypeError(f"{name} is a mapping parameter; got {value_type.__name__}")


def _safe_default_value(value: object) -> bool:
    if value is None or type(value) in _PRIMITIVES:
        return True
    if type(value) is tuple:
        return all(_safe_default_value(item) for item in value)
    return False


def _encode_default_value(value: object) -> object:
    if type(value) is tuple:
        return tuple(_encode_default_value(item) for item in value)
    return value


def _fast_default_call(
    plan: _ArgumentPlan,
    check: Callable[[dict[str, object]], None] | None,
) -> tuple[tuple[tuple[str, object], ...] | None, dict[str, object] | None]:
    """Precompute a zero-argument call when every default is immutable.

    The wrapper can then skip binding, validation, canonicalization, stale
    checks and parameter encoding for a hit. Any default the generic path
    could reject or resolve dynamically stays on that path.
    """
    if check is not None:
        return None, None
    defaults = plan.bind_defaults
    arguments: dict[str, object] = {}
    for name, default in zip(plan.names, defaults):
        if default is _NO_DEFAULT or not _safe_default_value(default):
            return None, None
        arguments[name] = default
    try:
        _canonicalize_ordered(arguments, plan)
    except Exception:
        return None, None
    for value in arguments.values():
        if not _safe_default_value(value):
            return None, None
    params = tuple(
        (name, _encode_default_value(value)) for name, value in arguments.items()
    )
    return params, arguments


def _check_sequence_units(value: object, *, recursive: bool = False) -> None:
    # A stored sequence cannot distinguish DBU coordinates from ordinary
    # integer microns. Never reuse one shape's artifact for the other.
    if isinstance(value, (kdb.Point, kdb.Box, kdb.Polygon)):
        raise TypeError(
            "DBU geometry cannot be a stored parameter; construct the kdb "
            "value inside the factory from plain coordinates"
        )
    if recursive and isinstance(value, (list, tuple, dict)):
        items = value.values() if isinstance(value, dict) else value
        for item in items:
            if isinstance(item, (list, tuple, dict)):
                _check_sequence_units(item, recursive=True)


def _canonical_arguments(
    bound: inspect.BoundArguments,
    param_specs: Sequence[tuple[str, str, bool, object]],
    types: dict[str, str] | None = None,
    defaults: dict[str, object] | None = None,
) -> None:
    """Give the body the values its call key names:
    `10.0` for a float parameter given `10`, `10` for an int one given
    `10.0`, as the store canonicalizes them."""
    if types is None:
        types = {spec[0]: spec[1] for spec in param_specs}
    if defaults is None:
        defaults = {spec[0]: spec[3] for spec in param_specs}
    for name, value in bound.arguments.items():
        if type(value) is int or (
            isinstance(value, int) and not isinstance(value, bool)
        ):
            if not -(2**63) <= value < 2**63:
                raise OverflowError(
                    f"{name}={value} does not fit a 64-bit integer parameter"
                )
        kind = types.get(name)
        if kind == "sequence":
            # Check before tuple conversion can strip the DBU tag.
            _check_sequence_units(value)
            if isinstance(value, list):
                value = tuple(value)
            elif value is not None and not isinstance(value, tuple):
                raise TypeError(
                    f"{name} is a tuple parameter, e.g. (0.1, 0.2); got {type(value).__name__}"
                )
            if value is None:
                bound.arguments[name] = None
                continue
            default = defaults.get(name)
            if isinstance(default, tuple) and len(default) == len(value):
                value = tuple(
                    float(item)
                    if isinstance(want, float)
                    and isinstance(item, int)
                    and not isinstance(item, bool)
                    else item
                    for item, want in zip(value, default)
                )
            bound.arguments[name] = value
        elif kind == "map":
            if value is not None and not isinstance(value, dict):
                raise TypeError(
                    f"{name} is a mapping parameter; got {type(value).__name__}"
                )
        elif kind == "float" and isinstance(value, int) and not isinstance(value, bool):
            bound.arguments[name] = float(value)
        elif (
            kind == "int"
            and isinstance(value, float)
            and value.is_integer()
            and abs(value) < 9.0e15
        ):
            bound.arguments[name] = int(value)


def _refuse_stale_arguments(bound: inspect.BoundArguments, name: str) -> None:
    """Refuse an argument made by a revision of its factory that this process
    no longer declares: the store would resolve
    its reference at the declared revision while the body uses the object."""
    for parameter, value in bound.arguments.items():
        if value is not None and type(value) not in _PRIMITIVES:
            _check_argument(value, name, parameter)


def _check_argument(value: object, name: str, parameter: str) -> None:
    value_type = type(value)
    if value is None or value_type in _PRIMITIVES:
        return
    if value_type in (list, tuple, dict):
        items = value.values() if value_type is dict else value
        for item in items:
            item_type = type(item)
            if item is not None and item_type not in _PRIMITIVES:
                _check_argument(item, name, parameter)
        return
    reference = getattr(value, "reference", None)
    if reference is None:
        # Match _param: literal maps contain values, not reference envelopes.
        if isinstance(value, (list, tuple, dict)):
            for item in value.values() if isinstance(value, dict) else value:
                if item is not None and type(item) not in _PRIMITIVES:
                    _check_argument(item, name, parameter)
        return
    revision = getattr(value, "revision", 0)
    if not revision:
        return
    definition = reference["definition"]
    current = _gdsf.factory(definition, "cell") or _gdsf.factory(definition, "xsection")
    if current is not None and current.code_hash != revision:
        raise RuntimeError(
            f"{name}: argument {parameter!r} was made by another revision of {definition} than "
            "this process declares (it was redeclared since); call it again"
        )
    if isinstance(value, (Component, CrossSection)):
        key = value.key if isinstance(value, Component) else value._artifact_key
        if key and _store()._argument_is_stale(key):
            raise RuntimeError(
                f"{name}: argument {parameter!r} was built from stale inputs "
                f"of {definition}; call it again"
            )


def _fast_signature(func: FunctionType) -> inspect.Signature | None:
    attrs = getattr(func, "__dict__", ())
    if "__signature__" in attrs or "__wrapped__" in attrs:
        return None
    code = func.__code__
    if code.co_flags & 0x0C:
        return None
    annotations = getattr(func, "__annotations__", None)
    if not isinstance(annotations, dict):
        return None
    defaults = func.__defaults__ or ()
    positional = code.co_argcount
    positional_only = code.co_posonlyargcount
    keyword_only = code.co_kwonlyargcount
    names = code.co_varnames
    keyword_defaults = func.__kwdefaults__ or {}
    parameter = inspect.Parameter
    empty = parameter.empty
    first_default = positional - len(defaults)
    parameters = []
    append = parameters.append
    for index in range(positional):
        kind = (
            parameter.POSITIONAL_ONLY
            if index < positional_only
            else parameter.POSITIONAL_OR_KEYWORD
        )
        name = names[index]
        append(
            parameter(
                name,
                kind,
                default=defaults[index - first_default]
                if index >= first_default
                else empty,
                annotation=annotations.get(name, empty),
            )
        )
    for index in range(positional, positional + keyword_only):
        name = names[index]
        append(
            parameter(
                name,
                parameter.KEYWORD_ONLY,
                default=keyword_defaults.get(name, empty),
                annotation=annotations.get(name, empty),
            )
        )
    return inspect.Signature(
        parameters, return_annotation=annotations.get("return", empty)
    )


def _factory_signature(
    func: Callable[..., object], qualified: str
) -> inspect.Signature:
    """Bind only inputs the store can name, before looking up a realization."""
    fast = _fast_signature(func) if type(func) is FunctionType else None
    if fast is not None and not any(
        isinstance(annotation, str) for annotation in func.__annotations__.values()
    ):
        return fast
    signature = fast if fast is not None else inspect.signature(func)
    namespace: dict[str, object] | None = None
    resolved = []
    changed = False
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            spelling = f"*{parameter.name}"
        elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
            if parameter.annotation is not inspect.Parameter.empty:
                # Some library wrappers advertise typed keyword options. Keep
                # the public declaration, but until the schema represents them
                # bind only the explicit arguments. This also keeps an empty
                # bag out of apply_defaults() and hence out of the body call.
                changed = True
                break
            spelling = f"**{parameter.name}"
        else:
            annotation = parameter.annotation
            if isinstance(annotation, str):
                if namespace is None:
                    namespace = getattr(inspect.unwrap(func), "__globals__", {})
                hint = _factory_annotation(annotation, namespace)
                if hint is not None:
                    parameter = parameter.replace(annotation=hint)
                    changed = True
            resolved.append(parameter)
            continue
        raise TypeError(
            f"Factory {qualified!r} cannot use {spelling}: variadic inputs are not "
            "part of the cache key. Declare explicit parameters instead."
        )
    if not changed:
        return signature
    return signature.replace(parameters=resolved)


def _require_defaults(signature: inspect.Signature, kind: str, qualified: str) -> None:
    """Every parameter of a declared factory must have a default, so a host can
    list and select the factory's **default realization** before any call. A required parameter would make the
    declaration invisible until something realized it.

    """
    required = [
        name
        for name, parameter in signature.parameters.items()
        if parameter.default is inspect.Parameter.empty
        and parameter.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if required:
        raise TypeError(
            f"{kind} {qualified!r} has parameters with no default "
            f"({', '.join(required)}); a declared factory must be callable with "
            f"no arguments so its default realization can be listed and "
            f"selected before any call"
        )


class _Default:
    """A parameter default that is a call to another factory, held unresolved.

    gdsfactory9 writes `component=coupler()` in a signature, which evaluates the
    call once, when the module is imported. gdsfactory10 must not: a component built
    before the store exists has no recorded inputs and no definition reference,
    so its content address is computed from whatever the store happens to hold
    at that moment — the *same* call then addresses a different artifact in
    another run, and every reference that records the address moves with it.

    So a default that needs a factory is held as the call and resolved in the
    cell wrapper, after the parameters are bound and before they are recorded.
    """

    __slots__ = ("factory", "args", "keywords")

    def __init__(
        self, factory: Callable[..., object], *args: object, **keywords: object
    ) -> None:
        self.factory = factory
        self.args = args
        self.keywords = keywords

    def resolve(self) -> object:
        return self.factory(*self.args, **self.keywords)

    def __repr__(self) -> str:
        name = getattr(self.factory, "__name__", self.factory)
        tail = "(…)" if (self.args or self.keywords) else "()"
        return f"<default {name}{tail}>"


def _callback_name(func: object, sources: dict[str, int] | None) -> str:
    """A callback is an input, not a zero-argument factory to probe."""
    qualname = getattr(func, "__qualname__", "")
    if (
        not qualname
        or inspect.ismethod(func)
        or (
            inspect.isbuiltin(func)
            and not inspect.ismodule(func.__self__)
            and func.__self__ is not None
        )
    ):
        raise TypeError(
            "a callback argument needs a stable name; use a module-level "
            "function with functools.partial keyword arguments or declare a factory"
        )
    name = f"{getattr(func, '__module__', '')}.{qualname}"
    if not inspect.isfunction(func) or name.startswith(
        "gdsfactory.component_functions."
    ):
        return name

    from gdsfactory._fingerprints import (
        _UNFINGERPRINTABLE,
        _callback_revision,
        _closure_text,
        _code_text,
        _digest,
    )

    revision = _callback_revision(func, sources)
    if revision is not None:
        name = f"{name}@{revision:016x}"
    if not (func.__closure__ or "<locals>" in qualname or "<lambda>" in qualname):
        return name

    # A module-level decorator can own bookkeeping in its closure (e.g.
    # @mirrors warning sets). Only trust the name when it still points to
    # this exact wrapper, not another closure with the same spelling.
    module = sys.modules.get(func.__module__)
    if module is not None and vars(module).get(qualname) is func:
        return name

    # A single qualified name can stand for different local functions,
    # different default arguments, and different captured values.
    try:
        captured = tuple(cell.cell_contents for cell in func.__closure__ or ())
    except ValueError:
        raise TypeError(f"callback {name} captures an unassigned variable") from None
    inputs = _closure_text(
        (
            func.__defaults__,
            tuple(sorted((func.__kwdefaults__ or {}).items())),
            captured,
        )
    )
    if inputs is _UNFINGERPRINTABLE:
        raise TypeError(
            f"callback {name} has a capture or default that cannot be fingerprinted; "
            "use a module-level function and bind keyword arguments instead"
        )
    digest = _digest(f"{_code_text(func.__code__)}:{inputs}".encode())
    return f"{name}@{digest:016x}"


def _cell_builder(func: Callable) -> tuple[str, Callable | None]:
    """Use the declared wrapper for an SDK implementation, never a second cell.

    Parameter encoding and routing must agree on the factory a callable
    denotes. Import only its matching module if the wrapper is still lazy.
    """
    name = getattr(func, "cell_name", None)
    if name is not None:
        return name, func
    name = f"{getattr(func, '__module__', '')}.{getattr(func, '__qualname__', '')}"
    prefix = "gdsfactory.component_functions."
    if not name.startswith(prefix):
        return name, func
    name = "gdsfactory.components." + name.removeprefix(prefix)
    builder = _gdsf.factory(name, "cell")
    if builder is None:
        import importlib

        module_name, _, attr = name.rpartition(".")
        try:
            builder = getattr(importlib.import_module(module_name), attr, None)
        except ImportError:
            builder = None
    return name, builder


def _call_params(
    bound: inspect.BoundArguments,
) -> tuple[list[tuple[str, object]], list[tuple[str, int]] | None]:
    """Encode one call and collect its callback sources for the build frame."""
    sources: dict[str, int] | None = None
    params = []
    append = params.append
    for key, value in bound.arguments.items():
        if value is None or type(value) in _PRIMITIVES:
            append((key, value))
        else:
            if sources is None:
                sources = {}
            append((key, _param(value, sources)))
    if sources:
        return params, list(sources.items())
    return params, None


@overload
def _param(
    value: Component | CrossSection, sources: dict[str, int] | None = None
) -> dict[str, object]: ...


@overload
def _param(value: object, sources: dict[str, int] | None = None) -> object: ...


def _param(value: object, sources: dict[str, int] | None = None) -> object:
    """A parameter value in the boundary form: an object carrying a definition
    reference becomes its kind-tagged dict, recursively. A bare (undeclared)
    cell becomes a content-addressed `cell` reference."""
    value_type = type(value)
    if value is None or value_type in _PRIMITIVES:
        return value
    if value_type is list or value_type is tuple:
        _check_sequence_units(value)
        return [
            item if item is None or type(item) in _PRIMITIVES else _param(item, sources)
            for item in value
        ]
    if value_type is dict:
        entries = {
            key: (
                inner
                if inner is None or type(inner) in _PRIMITIVES
                else _param(inner, sources)
            )
            for key, inner in value.items()
        }
        if "kind" in value:
            return {"kind": "map", "entries": entries}
        return entries
    reference = getattr(value, "reference", None)
    if isinstance(value, CrossSection) and (
        reference is None or reference["definition"] == "gdsf.builtin.rect"
    ):
        # Typed inline descriptors retain the grid even in nested arguments.
        reference = dict(value._literal_reference())
    if reference is None and callable(value):
        # A factory (or a partially applied one) is a spec: its name and bound
        # keywords.
        func, keywords = value, dict(getattr(value, "keywords", None) or {})
        while isinstance(func, functools.partial):
            if func.args:
                raise TypeError(
                    "partial factory and callback arguments must be bound by keyword"
                )
            keywords = {**(func.keywords or {}), **keywords}
            func = func.func
        name = getattr(func, "cross_section_name", None)
        if name is not None:
            kind = "cross_section"
            builder = func
        else:
            kind = "cell"
            name, builder = _cell_builder(func)
            if builder is func and getattr(func, "cell_name", None) is None:
                name = _callback_name(func, sources)
                builder = None
        # Record the *built* reference: a cross-section factory expands its own
        # defaults when called, so a bare factory would otherwise round-trip as
        # the defaults it resolved to, and the two netlists would differ.
        resolved_reference = None
        if builder is not None:
            try:
                resolved_reference = getattr(builder(**keywords), "reference", None)
            except Exception:
                resolved_reference = None
        if resolved_reference is not None:
            return resolved_reference
        return {
            "kind": kind,
            "definition": name,
            "params": {key: _param(inner, sources) for key, inner in keywords.items()},
        }
    if reference is None and isinstance(value, (list, tuple)):
        _check_sequence_units(value)
        # A sequence is spec'd element-wise, so a list of callables (a
        # `post_process`, say) hashes as a spec list.
        return [
            item if item is None or type(item) in _PRIMITIVES else _param(item, sources)
            for item in value
        ]
    if reference is None and isinstance(value, dict):
        # Encode what the factory actually receives. A profile-aware argument
        # is resolved before this point; a lookalike map is still user data.
        entries = {
            key: (
                inner
                if inner is None or type(inner) in _PRIMITIVES
                else _param(inner, sources)
            )
            for key, inner in value.items()
        }
        if "kind" in value:
            return {"kind": "map", "entries": entries}
        return entries
    if reference is None:
        if isinstance(value, Component):
            name = _store().remember_cell(value)
            return {"kind": "cell", "definition": name, "params": {}}
        return value
    return {
        "kind": reference["kind"],
        "definition": reference["definition"],
        # The native reference already contains canonical boundary values.
        "params": dict(reference["params"]),
    }


_ANNOTATIONS = {
    bool: "bool",
    int: "int",
    float: "float",
    str: "str",
    dict: "map",
    # A reference parameter declares its type. `CrossSectionSpec`
    # (a reference, a name, a dict spec or a factory) is the type-correct
    # annotation for a default that stays a lazy string the cell resolves; the concrete classes are accepted too.
    #
    CrossSection: "cross_section",
    _CrossSectionSpec: "cross_section",
    _CrossSectionSpec | None: "cross_section",
    Component: "cell",
    # A layer parameter declares its type, so the editor offers the layer
    # map's names.
    #
    _LayerSpec: "layer",
    _LayerSpec | None: "layer",
}

# Only a concrete type infers a parameter's type from its **default**; a union
# spec would match a dict or a plain string that names no cross-section.
_DEFAULT_TYPES = {
    bool: "bool",
    int: "int",
    float: "float",
    str: "str",
    dict: "map",
    CrossSection: "cross_section",
    Component: "cell",
}
_DEFAULT_TYPE_LOOKUP = {py_type: name for py_type, name in _DEFAULT_TYPES.items()}
_ANNOTATION_TYPE_CACHE: dict[object, str | None] = {}


def _annotation_type(annotation: object) -> str | None:
    """The base type an annotation names, unwrapping ``Annotated[...]``.

    Validation reads metadata separately; this function
    only needs the base type (``float``/``int``/...) for the stored schema.
    """
    try:
        return _ANNOTATION_TYPE_CACHE[annotation]
    except KeyError:
        pass
    except TypeError:
        return _annotation_type_uncached(annotation)
    result = _annotation_type_uncached(annotation)
    _ANNOTATION_TYPE_CACHE[annotation] = result
    return result


def _annotation_type_uncached(annotation: object) -> str | None:
    origin = _typing.get_origin(annotation)
    if origin is _typing.Annotated:
        arguments = _typing.get_args(annotation)
        if arguments:
            return _annotation_type(arguments[0]) or _ANNOTATIONS.get(arguments[0])
    return _ANNOTATIONS.get(origin)


def _param_specs(signature: inspect.Signature) -> list:
    """Build `(name, type, has_default, default)` from a function signature.`

    The type comes from the annotation, else the default's type, else `float`;
    bounds are not inferable from a signature and are left unset. A default that
    carries a definition reference is a `cross_section`/`cell` parameter.

    `has_default` tells a parameter with a `None` default (optional, unset) from
    one with no default (required): both send `None` as the value, and only the
    flag distinguishes them.
    """
    specs = []
    append = specs.append
    annotations = _ANNOTATIONS
    default_type_lookup = _DEFAULT_TYPE_LOOKUP
    parameter_cls = inspect.Parameter
    empty = parameter_cls.empty
    for parameter in signature.parameters.values():
        kind = parameter.kind
        if kind is parameter_cls.VAR_POSITIONAL or kind is parameter_cls.VAR_KEYWORD:
            continue
        annotation = parameter.annotation
        ty = annotations.get(annotation)
        if ty is None:
            ty = _annotation_type(annotation)
        default_value = parameter.default
        has_default = default_value is not empty
        default = None
        if has_default and default_value is not None:
            reference = getattr(default_value, "reference", None)
            if reference is not None:
                ty = ty or reference["kind"]
                default = _param(default_value)
            elif isinstance(default_value, tuple):
                ty = ty or "sequence"
                default = tuple(default_value)
            else:
                name = default_type_lookup.get(type(default_value))
                if name is not None:
                    ty = ty or name
                    # A `cell`/`cross_section` default is an object the
                    # store cannot hold: a `Component`/`CrossSection` is
                    # not a lazy reference or a `ParamInput`, so the
                    # type is what the spec records and the body keeps the
                    # value. Only a primitive default is also a value.
                    if name not in ("cell", "cross_section"):
                        default = (
                            _param(default_value) if name == "map" else default_value
                        )
                else:
                    for py_type, py_name in _DEFAULT_TYPES.items():
                        if isinstance(default_value, py_type):
                            ty = ty or py_name
                            if py_name not in ("cell", "cross_section"):
                                default = (
                                    _param(default_value)
                                    if py_name == "map"
                                    else default_value
                                )
                            break
        if ty is None and default_value is None:
            # No annotation and a `None` default: the parameter is
            # unconstrained, so anything may be passed — a cross-section
            # reference included. Inferring `float` from `None` used to reject
            # it and empty the whole contract.
            ty = "any"
        append((parameter.name, ty or "float", has_default, default))
    return specs
