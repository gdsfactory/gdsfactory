"""`@materializer`: a routing materializer declared in the store."""

from __future__ import annotations

import functools
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from types import FunctionType
from typing import TYPE_CHECKING, Protocol, cast, overload

from gdsfactory import _gdsf
from gdsfactory._fingerprints import (
    _declare_code,
    _digest,
    _next_generation,
    _refuse_if_stale,
    _source_file,
    _source_line,
)
from gdsfactory._materializer_properties import compile_properties
from gdsfactory._params import (
    _call_params,
    _canonical_arguments,
    _factory_signature,
    _param_specs,
    _refuse_stale_arguments,
    _require_defaults,
)
from gdsfactory._session import _build, _consume, _Consumed, _relative_source, _store
from gdsfactory._validate import _compile_checks

if TYPE_CHECKING:
    from gdsfactory._materializers import Route, Spine
    from gdsfactory._planning import ErrorSpine

    type _Work = Spine | ErrorSpine | Sequence[Spine | ErrorSpine]


_UNSET = object()


class _Materializer(Protocol):
    properties: dict[str, object]
    materializer_name: str
    domain: str | None
    code_hash: int
    handles_junctions: bool | None
    __name__: str

    def __call__(
        self, c: _gdsf.Component, spines: _Work, **config: object
    ) -> list[Route]: ...
    def place[E: ErrorSpine](
        self,
        c: _gdsf.Component,
        spines: Spine | E | Sequence[Spine | E],
        **config: object,
    ) -> list[Spine | E]: ...
    def place_all(
        self, c: _gdsf.Component, spines: _Work, **config: object
    ) -> list[Route]: ...
    def configure(self, **config: object) -> ConfiguredMaterializer: ...


@overload
def materializer(
    func: Callable[..., list[Spine] | None],
    *,
    name: str | None = None,
    domain: str | None = None,
    handles_junctions: bool | None = None,
    bend: object = ...,
    width: object = ...,
    spacing: object = ...,
    bend_model: object = ...,
    sbend: object = ...,
    meta: Mapping[str, object] | None = None,
) -> _Materializer: ...


@overload
def materializer(
    func: None = None,
    *,
    name: str | None = None,
    domain: str | None = None,
    handles_junctions: bool | None = None,
    bend: object = ...,
    width: object = ...,
    spacing: object = ...,
    bend_model: object = ...,
    sbend: object = ...,
    meta: Mapping[str, object] | None = None,
) -> Callable[[Callable[..., list[Spine] | None]], _Materializer]: ...


def materializer(
    func: Callable[..., list[Spine] | None] | None = None,
    *,
    name: str | None = None,
    domain: str | None = None,
    handles_junctions: bool | None = None,
    bend: object = _UNSET,
    width: object = _UNSET,
    spacing: object = _UNSET,
    bend_model: object = _UNSET,
    sbend: object = _UNSET,
    meta: Mapping[str, object] | None = None,
) -> _Materializer | Callable[[Callable[..., list[Spine] | None]], _Materializer]:
    """Declare a callable that places a batch of spines.

    Call `routes = mat(c, spines)` for checked placement: it stages the work
    atomically, raises `gf.UnplacedError` if anything is left over or failed
    to plan, and returns one `gf.Route` per input spine. For a step inside
    another recipe, use `mat.place(c, spines)`: it writes in place and returns
    the remaining spans.

    The body receives `(c, spines, **config)` and returns leftovers, or
    `None` if it placed everything. Give each configuration argument a
    default. Optionally bind overrides with `.configure(**config)`.

    `domain` (`"optical"`/`"electrical"`) and `handles_junctions` are static
    selection hints. `bend`, `width`, `spacing`, `bend_model` and `sbend`
    declare standard planning properties (supporting nested `gf.expr(...)`
    over configuration parameters in their declared units). Custom PDK
    metadata belongs in `meta={...}`. `.properties` reads the concrete values
    without running the materializer.
    """
    if func is None:
        return lambda inner: materializer(
            inner,
            name=name,
            domain=domain,
            handles_junctions=handles_junctions,
            bend=bend,
            width=width,
            spacing=spacing,
            bend_model=bend_model,
            sbend=sbend,
            meta=meta,
        )
    properties: dict[str, object] = {}
    if domain is not None:
        if not isinstance(domain, str):
            raise TypeError("materializer domain must be a string")
        properties["domain"] = domain
    if handles_junctions is not None:
        if not isinstance(handles_junctions, bool):
            raise TypeError("materializer handles_junctions must be a bool")
        properties["handles_junctions"] = handles_junctions
    for key, value in (
        ("bend", bend),
        ("width", width),
        ("spacing", spacing),
        ("bend_model", bend_model),
        ("sbend", sbend),
    ):
        if value is not _UNSET:
            properties[key] = value
    if meta is not None:
        if not isinstance(meta, Mapping):
            raise TypeError("materializer meta must be a mapping")
        properties["meta"] = dict(meta)
    func = cast(FunctionType, func)
    qualified = name or f"{func.__module__}.{func.__qualname__}"

    signature = _factory_signature(func, qualified)
    source_file = _source_file(func)
    code_hash, code_state = _declare_code(func, source_file)
    # The new shape: the function IS the implementation
    # `(c, spines, **config)`, so its first two parameters are the
    # materialization inputs, not config; the rest is the config.
    #
    _parameters = list(signature.parameters.values())
    takes_component = (
        len(_parameters) >= 2
        and _parameters[0].name in ("c", "component")
        and _parameters[1].name in ("spines", "spine")
    )
    bind_signature = (
        signature.replace(parameters=_parameters[2:]) if takes_component else signature
    )
    concrete, check = _compile_checks(bind_signature, qualified, factory=True)
    param_specs = _param_specs(concrete)
    try:
        source_line = _source_line(func)
    except (AttributeError, TypeError):
        source_line = 0

    if not takes_component:
        # The function IS the implementation: its shape is
        # `(c, spines, **config)`. The legacy `Polygons`/`BendsAndStraights`
        # factories are gone.
        #
        raise TypeError(
            f"materializer {qualified!r} must be shaped (c, spines, "
            f"**config); got {signature}"
        )

    _require_defaults(bind_signature, "materializer", qualified)
    evaluate = compile_properties(properties, bind_signature, qualified)
    defaults = concrete.bind()
    defaults.apply_defaults()
    default_properties = evaluate(defaults.arguments)
    # Module-level declarations share the scanner's module fingerprint. Local
    # factories can also capture decorator values absent from the body closure.
    if properties and (
        "<locals>" in func.__qualname__ or "<lambda>" in func.__qualname__
    ):
        code_hash = _digest(code_hash.to_bytes(8, "little") + repr(properties).encode())

    @functools.wraps(func)
    def wrapper(c: _gdsf.Component, spines: _Work, **config: object) -> list[Route]:
        """The function **is** the implementation: calling it
        runs the body over `spines`, writing into `c`, and requires the route
        complete (the checked face), returning one `Route` per spine.
        `.place` returns the leftovers; `.configure(**config)` is the factory
        face the store and hosts use."""
        return wrapper.place_all(c, spines, **config)

    def run_pass(
        c: _gdsf.Component, spines: list[Spine], **config: object
    ) -> list[Spine] | None:
        _refuse_if_stale(wrapper, func, qualified)
        bound = signature.bind(c, spines, **config)
        bound.apply_defaults()
        if check is not None:
            check(bound.arguments)
        _canonical_arguments(bound, param_specs)
        _refuse_stale_arguments(bound, qualified)
        from gdsfactory._context import enter, leave

        token = enter(func.__module__)
        try:
            return func(*bound.args, **bound.kwargs)
        finally:
            leave(token)

    def place[E: ErrorSpine](
        c: _gdsf.Component, spines: Spine | E | Sequence[Spine | E], **config: object
    ) -> list[Spine | E]:
        """Run the body in place and return the leftovers (composable, partial)."""
        from gdsfactory._materializers import place as place_pass

        return place_pass(c, functools.partial(run_pass, **config), spines)

    def place_all(c: _gdsf.Component, spines: _Work, **config: object) -> list[Route]:
        """Run the body and require that every spine is placed (checked)."""
        from gdsfactory._materializers import place_all as place_checked
        from gdsfactory._materializers import require_placed

        # The atomic route driver skips an empty batch. Direct materializer
        # calls still bind, validate and run the implementation in this case.
        if not spines:
            require_placed(place(c, spines, **config))
            return []
        return place_checked(c, functools.partial(run_pass, **config), spines)

    source_decl = (_relative_source(source_file), source_line) if source_file else None
    declared_stores: set[str] = set()

    def _ensure_declared(session: _gdsf.Session) -> None:
        path = session.path
        if path in declared_stores:
            return
        session.declare(qualified, "materializer", code_hash, param_specs, source_decl)
        declared_stores.add(path)

    def configure(**config: object) -> ConfiguredMaterializer:
        """The factory face: stage the config at these
        parameters and return the configured materializer, for the store and a
        route's reference. Nothing is realized by the declaration itself."""
        _refuse_if_stale(wrapper, func, qualified)
        bound = bind_signature.bind(**config)
        bound.apply_defaults()
        if check is not None:
            check(bound.arguments)
        _canonical_arguments(bound, param_specs)
        _refuse_stale_arguments(bound, qualified)
        resolved = evaluate(bound.arguments)
        params, sources = _call_params(bound)
        from gdsfactory._context import context_id, enter, leave

        token = enter(func.__module__)
        try:
            session = _store()
            _ensure_declared(session)
            # The build's context, not the declaring module's: nothing escapes the
            # context inside a build, so a library cell
            # called from a foundry project is realized and keyed in that project's
            # process. `context_id()` is the entered build's module's process.
            context = context_id()
            materializer_object = ConfiguredMaterializer(
                declaration, config, dict(params), resolved
            )
            staged = materializer_object.config()

            def lookup() -> tuple[dict[str, object], int] | None:
                return session.lookup_materializer(
                    qualified, code_hash, params, context
                )

            def run(consumed: _Consumed) -> tuple[dict[str, object], int]:
                return staged, session.stage_materializer(
                    qualified, code_hash, params, staged, consumed, context
                )

            _config, key = _build(
                session, lookup, run, qualified, code_hash, sources=sources
            )
        finally:
            leave(token)
        _consume(key)
        return materializer_object

    declaration = cast(_Materializer, wrapper)
    wrapper.place = place
    wrapper.place_all = place_all
    wrapper.configure = configure
    wrapper.materializer_name = qualified
    wrapper.code_hash = code_hash
    declaration.properties = default_properties
    wrapper.domain = domain
    wrapper.handles_junctions = handles_junctions
    wrapper._gdsf_generation = _next_generation()
    wrapper._gdsf_spec = getattr(sys.modules.get(func.__module__), "__spec__", None)
    wrapper._gdsf_code = code_state
    _gdsf.register_factory("materializer", qualified, wrapper)
    if (session := _gdsf.current_session()) is not None:
        _ensure_declared(session)
    else:
        _gdsf.Session._register_declaration(
            qualified, "materializer", code_hash, param_specs, source_decl
        )
    return declaration


def _resolve_materializer(
    name: str,
) -> _Materializer | Callable[..., list[Spine] | None]:
    """Resolve a leaf in the build or load an explicit implementation."""
    if "." not in name:
        resolved = _gdsf.resolve_materializer_name(name)
        if resolved is None:
            raise LookupError(f"no materializer named {name!r}")
        name = resolved
    wrapper = _gdsf.factory(name, "materializer")
    if wrapper is not None:
        return wrapper
    import importlib
    import sys

    module, _, leaf = name.rpartition(".")
    importlib.import_module(module)
    return getattr(sys.modules[module], leaf)


def _copy_argument(value: object) -> object:
    """Snapshot mutable inputs without copying cells, profiles or callbacks."""
    if type(value) is list:
        return [_copy_argument(item) for item in value]
    if type(value) is tuple:
        return tuple(_copy_argument(item) for item in value)
    if type(value) is dict:
        return {key: _copy_argument(item) for key, item in value.items()}
    return value


class ConfiguredMaterializer:
    """A materializer at given parameters.

    The decorated function IS the implementation, and it is a **pass**: it
    writes into a component over a work-list of spines and returns the
    leftovers. The two faces are the SDK's own:

    * ``place(component, spines)`` runs it and returns the leftovers —
      composable with ``chain``/``place`` (the **partial** face);
    * ``place_all(component, spines)`` (and ``mat(component, spines)``) requires
      all of it placed and raises `UnplacedError` otherwise (the **checked**
      face).

    ``.configure(**config)`` and placement calls override earlier explicit
    arguments, like ``functools.partial``. ``.properties`` contains resolved
    metadata; ``.config()`` serializes the function, parameters and metadata.

    """

    def __init__(
        self,
        declaration: _Materializer,
        explicit: dict[str, object],
        params: dict[str, object],
        properties: dict[str, object],
    ) -> None:
        self._declaration = declaration
        # Only caller-supplied arguments are pinned. Derived defaults must be
        # recalculated when a later override changes one of their inputs.
        self._explicit = {
            name: _copy_argument(value) for name, value in explicit.items()
        }
        self.properties = properties
        self.materializer_name = declaration.materializer_name
        self.__name__ = declaration.__name__
        self.domain = declaration.domain
        self.handles_junctions = declaration.handles_junctions
        self.code_hash = self.revision = declaration.code_hash
        self.reference = {
            "kind": "materializer",
            "definition": self.materializer_name,
            "params": params,
        }

    def config(self) -> dict:
        config = {
            "kind": {
                "function": {
                    "name": self.materializer_name,
                    "params": json.dumps(self.reference["params"]),
                }
            },
            "properties": deepcopy(self.properties),
        }
        if self.domain is not None:
            config["domain"] = self.domain
        if self.handles_junctions is not None:
            config["handles_junctions"] = self.handles_junctions
        return config

    def _arguments(self, overrides: dict[str, object]) -> dict[str, object]:
        return {
            name: _copy_argument(value) for name, value in self._explicit.items()
        } | overrides

    def configure(self, **config: object) -> ConfiguredMaterializer:
        return self._declaration.configure(**self._arguments(config))

    def place[E: ErrorSpine](
        self,
        c: _gdsf.Component,
        spines: Spine | E | Sequence[Spine | E],
        **config: object,
    ) -> list[Spine | E]:
        """Run over `spines`, returning the leftovers (partial)."""
        return self._declaration.place(c, spines, **self._arguments(config))

    def place_all(
        self, c: _gdsf.Component, spines: _Work, **config: object
    ) -> list[Route]:
        """Run over `spines`, requiring all of them placed (checked)."""
        return self._declaration.place_all(c, spines, **self._arguments(config))

    def __call__(
        self, c: _gdsf.Component, spines: _Work, **config: object
    ) -> list[Route]:
        """`mat(c, spines)` is the checked `place_all` face."""
        return self.place_all(c, spines, **config)
