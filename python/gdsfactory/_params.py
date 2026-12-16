"""A factory's parameters at the boundary.

The declared schema a decorator records (`_param_specs`, `Range`), the
boundary form a reference argument travels in (`_param`), and the defaults that
are factory calls held unresolved until the call (`_Default`).

"""

from __future__ import annotations

import functools
import inspect
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, overload

from gdsfactory import _gdsf
from gdsfactory._gdsf import Component, CrossSection
from gdsfactory._session import _store
from gdsfactory.cross_section import CrossSectionSpec as _CrossSectionSpec
from gdsfactory.typings import LayerSpec as _LayerSpec

if TYPE_CHECKING:
    from collections.abc import Sequence


def _canonical_arguments(
    bound: inspect.BoundArguments, param_specs: Sequence[tuple[str, str, bool, object]]
) -> None:
    """Give the body the values its call key names:
    `10.0` for a float parameter given `10`, `10` for an int one given
    `10.0`, as the store canonicalizes them."""
    types = {spec[0]: spec[1] for spec in param_specs}
    defaults = {spec[0]: spec[3] for spec in param_specs}
    for name, value in list(bound.arguments.items()):
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and not -(2**63) <= value < 2**63
        ):
            raise OverflowError(
                f"{name}={value} does not fit a 64-bit integer parameter"
            )
        kind = types.get(name)
        if kind == "sequence":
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
        reference = getattr(value, "reference", None)
        revision = getattr(value, "revision", 0)
        if reference is None or not revision:
            continue
        definition = reference["definition"]
        current = _gdsf.factory(definition, "cell") or _gdsf.factory(
            definition, "xsection"
        )
        if current is not None and current.code_hash != revision:
            raise RuntimeError(
                f"{name}: argument {parameter!r} was made by another revision of {definition} than "
                "this process declares (it was redeclared since); call it again"
            )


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


def _callback_name(func: object) -> str:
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

    revision = _callback_revision(func)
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


@overload
def _param(value: Component | CrossSection) -> dict[str, object]: ...


@overload
def _param(value: object) -> object: ...


def _param(value: object) -> object:
    """A parameter value in the boundary form: an object carrying a definition
    reference becomes its kind-tagged dict, recursively. A bare (undeclared)
    cell becomes a content-addressed `cell` reference."""
    reference = getattr(value, "reference", None)
    if reference is None and isinstance(value, CrossSection):
        # An anonymous profile (no factory reference) is still a spec: name its
        # built-in core profile.
        reference = dict(value.port_reference())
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
        name = getattr(func, "cross_section_name", None) or getattr(
            func, "cell_name", None
        )
        declared = name is not None
        if name is None:
            name = _callback_name(func)
        # The `@gdsfactory.xsection` decorator marks the factory; the module name is
        # not the tell (a project's cross-sections live in any module).
        kind = (
            "cross_section"
            if getattr(func, "cross_section_name", None) is not None
            else "cell"
        )
        # A generated wrapper defaults a cell dependency to the implementation
        # function under `component_functions`, which carries no factory
        # reference; name (and build through) the umbrella wrapper it mirrors.
        # Only a declared factory can supply a realized reference. Never
        # execute user callbacks just to find out what they return.
        builder = func if declared else None
        if kind == "cell" and name.startswith("gdsfactory.component_functions."):
            name = (
                "gdsfactory.components."
                + name[len("gdsfactory.component_functions.") :]
            )
            builder = _gdsf.factory(name, "cell")
            if builder is None:
                import importlib

                module_name, _, attr = name.rpartition(".")
                try:
                    builder = getattr(importlib.import_module(module_name), attr, None)
                except Exception:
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
            "params": {key: _param(inner) for key, inner in keywords.items()},
        }
    if reference is None and isinstance(value, (list, tuple)):
        # A sequence is spec'd element-wise, so a list of callables (a
        # `post_process`, say) hashes as a spec list.
        return [_param(item) for item in value]
    if reference is None and isinstance(value, dict):
        entries = {key: _param(inner) for key, inner in value.items()}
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


class Range:
    """A parameter's numeric bound, for an ``Annotated`` type.

    Declare a bound on the parameter itself, so it travels with the signature
    and the scanner reads it for a pcell, a cross-section and a model alike::

        length: Annotated[float, gdsfactory.Range(1.0, 1000.0)] = 10.0

    A reversed range is normalized by the reader, not here.
    """

    __slots__ = ("min", "max")

    def __init__(self, min: float, max: float) -> None:
        self.min = float(min)
        self.max = float(max)

    def __repr__(self) -> str:
        return f"gdsfactory.Range({self.min}, {self.max})"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Range) and self.min == other.min and self.max == other.max
        )

    # Hashable so an `Annotated[float, Range(...)]` annotation (which hashes its
    # metadata) can be looked up in the type table.
    def __hash__(self) -> int:
        return hash((self.min, self.max))


def _annotation_type(annotation: object) -> str | None:
    """The base type an annotation names, unwrapping ``Annotated[...]``.

    The bounds an ``Annotated`` carries are the scanner's to read; the runtime
    only needs the base type (``float``/``int``/...) for the stored schema.
    """
    import typing as _typing

    if _typing.get_origin(annotation) is _typing.Annotated:
        arguments = _typing.get_args(annotation)
        if arguments:
            return _annotation_type(arguments[0]) or _ANNOTATIONS.get(arguments[0])
    return _ANNOTATIONS.get(_typing.get_origin(annotation))


def _param_specs(signature: inspect.Signature) -> list:
    """Build `(name, type, has_default, default)` from a function signature.`

    The type comes from the annotation, else the default's type, else `float`;
    bounds are not inferable from a signature and are left unset. A default that
    carries a definition reference is a `cross_section`/`cell` parameter.

    `has_default` tells a parameter with a `None` default (optional, unset) from
    one with no default (required): both send `None` as the value, and only the
    flag distinguishes them.
    """
    import inspect as _inspect

    specs = []
    for parameter in signature.parameters.values():
        if parameter.kind in (
            _inspect.Parameter.VAR_POSITIONAL,
            _inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        ty = _ANNOTATIONS.get(parameter.annotation)
        if ty is None:
            ty = _annotation_type(parameter.annotation)
        has_default = parameter.default is not _inspect.Parameter.empty
        default = None
        if has_default and parameter.default is not None:
            reference = getattr(parameter.default, "reference", None)
            if reference is not None:
                ty = ty or reference["kind"]
                default = _param(parameter.default)
            elif isinstance(parameter.default, tuple):
                ty = ty or "sequence"
                default = tuple(parameter.default)
            else:
                for py_type, name in _DEFAULT_TYPES.items():
                    if isinstance(parameter.default, py_type):
                        ty = ty or name
                        # A `cell`/`cross_section` default is an object the
                        # store cannot hold: a `Component`/`CrossSection` is
                        # not a lazy reference or a `ParamInput`, so the
                        # type is what the spec records and the body keeps the
                        # value. Only a primitive default is also a value.
                        if name not in ("cell", "cross_section"):
                            default = (
                                _param(parameter.default)
                                if name == "map"
                                else parameter.default
                            )
                        break
        if ty is None and parameter.default is None:
            # No annotation and a `None` default: the parameter is
            # unconstrained, so anything may be passed — a cross-section
            # reference included. Inferring `float` from `None` used to reject
            # it and empty the whole contract.
            ty = "any"
        specs.append((parameter.name, ty or "float", has_default, default))
    return specs
