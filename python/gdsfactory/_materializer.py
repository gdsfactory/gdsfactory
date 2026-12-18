"""`@materializer`: a routing materializer declared in the store."""

from __future__ import annotations

import functools
import json
import sys
from collections.abc import Callable
from types import FunctionType
from typing import TYPE_CHECKING, Protocol, cast, overload

from gdsfactory import _gdsf
from gdsfactory._fingerprints import (
    _declare_code,
    _next_generation,
    _refuse_if_stale,
    _source_file,
    _source_line,
)
from gdsfactory._params import (
    _call_params,
    _canonical_arguments,
    _factory_signature,
    _param,
    _param_specs,
    _refuse_stale_arguments,
    _require_defaults,
)
from gdsfactory._session import _build, _consume, _Consumed, _relative_source, _store
from gdsfactory._validate import _compile_checks

if TYPE_CHECKING:
    from gdsfactory._materializers import Spine


class _Materializer(Protocol):
    materializer_name: str
    domain: str | None
    code_hash: int
    handles_junctions: bool | None
    __name__: str

    def __call__(
        self, c: _gdsf.Component, spines: list[Spine], **config: object
    ) -> _gdsf.Component: ...
    def place(
        self, c: _gdsf.Component, spines: list[Spine], **config: object
    ) -> list[Spine] | None: ...
    def place_all(
        self, c: _gdsf.Component, spines: list[Spine], **config: object
    ) -> _gdsf.Component: ...
    def configure(self, **config: object) -> ConfiguredMaterializer: ...


@overload
def materializer(
    func: Callable[..., list[Spine] | None],
    *,
    name: str | None = None,
    domain: str | None = None,
    handles_junctions: bool | None = None,
) -> _Materializer: ...


@overload
def materializer(
    func: None = None,
    *,
    name: str | None = None,
    domain: str | None = None,
    handles_junctions: bool | None = None,
) -> Callable[[Callable[..., list[Spine] | None]], _Materializer]: ...


def materializer(
    func: Callable[..., list[Spine] | None] | None = None,
    *,
    name: str | None = None,
    domain: str | None = None,
    handles_junctions: bool | None = None,
) -> _Materializer | Callable[[Callable[..., list[Spine] | None]], _Materializer]:
    """Declare a routing materializer factory.

    The function **is** the implementation, shaped `(c, spines, **config)`: it
    writes into `c` over the `spines` work-list. The function may take
    parameters with defaults; a call returns a materializer **realization** of
    it at those parameters, staged in the store under the qualified name.

    `domain` (`"optical"`/`"electrical"`) and `handles_junctions` are the
    declaration a host reads for selection and to refuse a junction before
    realizing; `handles_junctions` overrides the realized
    materializer's own capability when given.
    """
    if func is None:
        return lambda inner: materializer(
            inner,
            name=name,
            domain=domain,
            handles_junctions=handles_junctions,
        )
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

    @functools.wraps(func)
    def wrapper(
        c: _gdsf.Component, spines: list[Spine], **config: object
    ) -> _gdsf.Component:
        """The function **is** the implementation: calling it
        runs the body over `spines`, writing into `c`, and requires the route
        complete (the checked face). `.place` returns the leftovers;
        `.configure(**config)` is the factory face the store and hosts use."""
        return wrapper.place_all(c, spines, **config)

    def place(
        c: _gdsf.Component, spines: list[Spine], **config: object
    ) -> list[Spine] | None:
        """Run the body and return the leftovers (composable, partial)."""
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

    def place_all(
        c: _gdsf.Component, spines: list[Spine], **config: object
    ) -> _gdsf.Component:
        """Run the body and require that every spine is placed (checked)."""
        from gdsfactory._materializers import require_placed

        require_placed(place(c, spines, **config))
        return c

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
                place, dict(bound.arguments), qualified, code_hash
            )
            config = materializer_object.config()
            # The declared junction capability overrides the materializer's own, so
            # a rule and its declaration cannot drift.
            if handles_junctions is not None:
                config["handles_junctions"] = bool(handles_junctions)
            if domain is not None:
                config["domain"] = domain

            def lookup() -> tuple[dict[str, object], int] | None:
                return session.lookup_materializer(
                    qualified, code_hash, params, context
                )

            def run(consumed: _Consumed) -> tuple[dict[str, object], int]:
                return config, session.stage_materializer(
                    qualified, code_hash, params, config, consumed, context
                )

            _config, key = _build(
                session, lookup, run, qualified, code_hash, sources=sources
            )
        finally:
            leave(token)
        materializer_object.reference = {
            "kind": "materializer",
            "definition": qualified,
            "params": {name: _param(value) for name, value in bound.arguments.items()},
        }
        materializer_object.revision = code_hash
        _consume(key)
        return materializer_object

    wrapper.place = place
    wrapper.place_all = place_all
    wrapper.configure = configure
    wrapper.materializer_name = qualified
    wrapper.code_hash = code_hash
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
    # Every parameter must have a default: the declared-default call is what an
    # on-demand realization uses. Nothing is realized here.
    _require_defaults(bind_signature, "materializer", qualified)
    return cast(_Materializer, wrapper)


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

    ``gf.route(c, spines, mat)`` runs it checked over every spine at once. ``.config()`` is the serializable ``{"function": {...}}``
    config.

    """

    def __init__(
        self,
        func: Callable[..., list[Spine] | None],
        arguments: dict[str, object],
        qualified: str,
        code_hash: int,
    ) -> None:
        self._func = func
        self._arguments = arguments
        self._qualified = qualified
        self.revision = code_hash
        self.reference = {
            "kind": "materializer",
            "definition": qualified,
            "params": {name: _param(value) for name, value in arguments.items()},
        }

    def config(self) -> dict:
        return {
            "kind": {
                "function": {
                    "name": self._qualified,
                    "params": json.dumps(
                        {name: _param(value) for name, value in self._arguments.items()}
                    ),
                }
            },
        }

    def _run(
        self, component: _gdsf.Component, spines: list[Spine]
    ) -> list[Spine] | None:
        """The implementation as a two-argument materializer for
        `place`/`place_all`."""
        return self._func(component, spines, **self._arguments)

    def place(self, component: _gdsf.Component, spines: list[Spine]) -> list[Spine]:
        """Run over `spines`, returning the leftovers — the
        composable, **partial** face."""
        from gdsfactory._materializers import place

        return place(component, self._run, spines)

    def place_all(
        self, component: _gdsf.Component, spines: list[Spine]
    ) -> _gdsf.Component:
        """Run over `spines`, requiring that all of them are placed — the
        **checked** face."""
        from gdsfactory._materializers import place_all

        return place_all(component, self._run, spines)

    def __call__(
        self, component: _gdsf.Component, spines: list[Spine]
    ) -> _gdsf.Component:
        """`mat(component, spines)` is the checked `place_all` face."""
        return self.place_all(component, spines)
