"""A factory's parameters at the boundary.

The declared schema a decorator records (`_param_specs`, `Range`), the
boundary form a reference argument travels in (`_param`), and the defaults that
are factory calls held unresolved until the call (`_Default`).

"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, overload

from gdsfactory import _gdsf, kdb
from gdsfactory._gdsf import Component, CrossSection
from gdsfactory._session import _store
from gdsfactory.cross_section import CrossSectionSpec as _CrossSectionSpec
from gdsfactory.typings import LayerSpec as _LayerSpec

if TYPE_CHECKING:
    from collections.abc import Sequence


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
        _check_argument(value, name, parameter)


def _check_argument(value: object, name: str, parameter: str) -> None:
    reference = getattr(value, "reference", None)
    if reference is None:
        # Match _param: literal maps contain values, not reference envelopes.
        if isinstance(value, (list, tuple, dict)):
            for item in value.values() if isinstance(value, dict) else value:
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


def _factory_signature(
    func: Callable[..., object], qualified: str
) -> inspect.Signature:
    """Bind only inputs the store can name, before looking up a realization."""
    signature = inspect.signature(func)
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            spelling = f"*{parameter.name}"
        elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
            if parameter.annotation is not inspect.Parameter.empty:
                # Some library wrappers advertise typed keyword options. Keep
                # the public declaration, but until the schema represents them
                # bind only the explicit arguments. This also keeps an empty
                # bag out of apply_defaults() and hence out of the body call.
                return signature.replace(
                    parameters=list(signature.parameters.values())[:-1]
                )
            spelling = f"**{parameter.name}"
        else:
            continue
        raise TypeError(
            f"Factory {qualified!r} cannot use {spelling}: variadic inputs are not "
            "part of the cache key. Declare explicit parameters instead."
        )
    return signature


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


@overload
def _param(value: Component | CrossSection) -> dict[str, object]: ...


@overload
def _param(value: object) -> object: ...


def _param(value: object) -> object:
    """A parameter value in the boundary form: an object carrying a definition
    reference becomes its kind-tagged dict, recursively. A bare (undeclared)
    cell becomes a content-addressed `cell` reference."""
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
            keywords = {**(func.keywords or {}), **keywords}
            func = func.func
        if any(arg is not None for arg in getattr(value, "args", ())):
            return value
        name = getattr(func, "cross_section_name", None) or getattr(
            func, "cell_name", None
        )
        if name is None:
            name = (
                f"{getattr(func, '__module__', '')}.{getattr(func, '__qualname__', '')}"
            )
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
        builder = func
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
        _check_sequence_units(value)
        # A sequence is spec'd element-wise, so a list of callables (a
        # `post_process`, say) hashes as a spec list.
        return [_param(item) for item in value]
    if reference is None and isinstance(value, dict):
        # Encode what the factory actually receives. A profile-aware argument
        # is resolved before this point; a lookalike map is still user data.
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
