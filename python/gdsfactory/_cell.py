"""gdsfactory10's mirror of gdsfactory9's ``_cell.py``: the `@cell`
decorator, and its `vcell`/`schematic_cell`/`cell_with_module_name` spellings.

`cell` lives here, where gdsfactory9 defines it, so its `@mirrors` declaration is
compared with gdsfactory9's signature.

"""

from __future__ import annotations

import functools
import inspect
import os
import sys
import warnings
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import FunctionType
from typing import Annotated, ParamSpec, Protocol, TypedDict, Unpack, cast, overload

from gdsfactory import _gdsf, _progress
from gdsfactory._fingerprints import (
    _declare_code,
    _next_generation,
    _refuse_if_stale,
    _source_file,
    _source_line,
)
from gdsfactory._gdsf import Component
from gdsfactory._migration import GdsfDivergenceWarning, MirrorAdded, mirrors
from gdsfactory._params import (
    _canonical_arguments,
    _check_sequence_units,
    _Default,
    _factory_signature,
    _param,
    _param_specs,
    _refuse_stale_arguments,
)
from gdsfactory._resolve import _rehydrate
from gdsfactory._session import (
    _build,
    _consume,
    _Consumed,
    _frames,
    _observe,
    _observed,
    _recheck_observed,
    _relative_source,
    _store,
)


def _completed_cell(name: str, built: bool) -> None:
    kind = "built" if built else "hit"
    leaf = name.rsplit(".", 1)[-1].replace("\n", " ").replace("\r", " ")[:100]
    _progress.emit(f"{kind}:{len(_frames())}:{leaf}")


class ComponentFunc(Protocol):
    """Protocol for a cell factory, as gdsfactory9's."""

    def __call__(self, *args: object, **kwargs: object) -> Component: ...


class ComponentAllAngleFunc(Protocol):
    """Protocol for an all-angle cell factory, as gdsfactory9's."""

    def __call__(self, *args: object, **kwargs: object) -> Component: ...


ComponentParams = ParamSpec("ComponentParams")
"""The parameters of a cell factory, as gdsfactory's."""


class _CellOptions(TypedDict, total=False):
    check_ports: bool
    symbol: str | None
    schematic: str | os.PathLike[str] | None
    check_instances: str | bool | None
    basename: str | None
    register_factory: bool
    post_process: Iterable[Callable[[Component], None]] | None
    tags: Sequence[str]
    ports: dict[str, list[str]] | None


_Factory = Callable[..., Component]


class _LazyCellWithModuleName:
    """gdsfactory9's `cell_with_module_name`; gdsfactory10's `cell` already qualifies."""

    @overload
    def __call__(self, func: _Factory, /) -> _Cell: ...
    @overload
    def __call__(
        self, **kwargs: Unpack[_CellOptions]
    ) -> Callable[[_Factory], _Cell]: ...
    def __call__(
        self, *args: _Factory, **kwargs: Unpack[_CellOptions]
    ) -> _Cell | Callable[[_Factory], _Cell]:
        if not args:
            return cell(**kwargs)
        return cell(*args, **kwargs)


cell_with_module_name = _LazyCellWithModuleName()
"""gdsfactory's `cell_with_module_name`, forwarding to `cell`."""


class _Cell(Protocol[ComponentParams]):
    cell_name: str
    code_hash: int
    symbol: str | None
    schematic: str | os.PathLike[str] | None
    tags: tuple[str, ...]
    __name__: str

    def __call__(
        self, *args: ComponentParams.args, **kwargs: ComponentParams.kwargs
    ) -> Component: ...


class _SchematicCell(_Cell[...], Protocol):
    is_gf_schematic_cell: bool


@overload
def cell(
    _func: Callable[ComponentParams, Component],
    /,
    *,
    check_ports: bool = True,
    symbol: Annotated[str | None, MirrorAdded] = None,
    schematic: Annotated[str | os.PathLike[str] | None, MirrorAdded] = None,
    check_instances: str | bool | None = None,
    basename: str | None = None,
    register_factory: bool = True,
    post_process: Iterable[Callable[[Component], None]] | None = None,
    tags: Sequence[str] | None = (),
    ports: dict[str, list[str]] | None = None,
    **legacy: object,
) -> _Cell[ComponentParams]: ...


@overload
def cell(
    _func: None = None,
    /,
    *,
    check_ports: bool = True,
    symbol: Annotated[str | None, MirrorAdded] = None,
    schematic: Annotated[str | os.PathLike[str] | None, MirrorAdded] = None,
    check_instances: str | bool | None = None,
    basename: str | None = None,
    register_factory: bool = True,
    post_process: Iterable[Callable[[Component], None]] | None = None,
    tags: Sequence[str] | None = (),
    ports: dict[str, list[str]] | None = None,
    **legacy: object,
) -> Callable[[Callable[ComponentParams, Component]], _Cell[ComponentParams]]: ...


# The migration wrapper accepts arbitrary legacy keywords, warns, then
# drops them before binding the declared arguments.
@overload
def cell(**legacy: object) -> Callable[[_Factory], _Cell]: ...


@mirrors(
    "gdsfactory._cell.cell",
    removed={
        "add_port_layers": "gdsfactory10 has no netlist layer mapping; draw port markers with `add_pins` / `create_pin`",
        "cache": "the store is the cache",
        "debug_names": "gdsfactory10 names a cell <module>.<leaf>, not by its parameters",
        "drop_params": "gdsfactory10 keys an artifact by every declared parameter; dropping one would collapse distinct calls onto one artifact",
        "info": "set `component.info` in the cell body; gdsfactory10 keeps one place for a cell's info",
        "layout_cache": "the store is the cache",
        "lvs_equivalent_ports": "gdsfactory10 has no factory registry (kfactory's `kcl.factories`) to record it on",
        "overwrite_existing": "the store is the cache",
        "schematic_function": "gdsfactory10's schematic is a circuit file (`schematic=`), not a function",
        "set_name": "the store names a cell from its artifact; an unnamed cell has no gdsfactory10 meaning",
        "set_settings": "the store records every call's parameters as the component's settings",
        "snap_ports": "gdsfactory10 keeps exact port centres; snapping happens when GDS is written",
        "with_module_name": "gdsfactory10 already qualifies a cell name with its module",
    },
    adds=("schematic", "symbol"),
)
def cell(
    _func: Callable[..., Component] | None = None,
    /,
    *,
    check_ports: bool = True,
    symbol: Annotated[str | None, MirrorAdded] = None,
    schematic: Annotated[str | os.PathLike[str] | None, MirrorAdded] = None,
    check_instances: str | bool | None = None,
    basename: str | None = None,
    register_factory: bool = True,
    post_process: Iterable[Callable[[Component], None]] | None = None,
    tags: Sequence[str] | None = (),
    ports: dict[str, list[str]] | None = None,
) -> (
    Callable[..., Component]
    | Callable[[Callable[..., Component]], Callable[..., Component]]
):
    """Declare a parametric cell.

    Use `@gdsfactory.cell` or `@gdsfactory.cell(symbol="mmi1x2")`. `symbol` names an SVG in
    the embedded symbol library (for example `straight`, `bend`, `mmi1x2`); the
    schematic editor draws it and anchors the realized ports to its stubs.

    `schematic` is the path to the hand-authored schematic circuit file this
    cell realizes: the projected circuit then points back at
    it, and an annotated layout view compares the realized layout against it.
    `check_instances` (gdsfactory/kfactory's instance checker) is accepted for
    compatibility and ignored: gdsfactory10's store owns resolution.

    `tags` are descriptive labels recorded with the definition (gdsfactory9's
    `tags`); `gdsfactory.factories_by_tag` selects the cells that carry one. Tags are
    presentation metadata, never part of the content key, so changing them does
    not rebuild a cell. `tags=None` is accepted as no tags.

    `check_ports` (default `True`) raises `ValueError` when the returned
    component has two ports of one name. `post_process` functions are called
    in order on the returned component before the store stages it, so they
    are part of the stored artifact; the decorator's arguments are in the
    module's fingerprint, so changing them rebuilds the cell. `ports` (a
    gdsfactory9 `PortsDefinition`, ports named by side `right`, `top`, `left`,
    `bottom`) is checked against the returned ports as gdsfactory9 does.
    `register_factory=False` declares the cell when it is first called, not
    when its module is imported.

    `snap_ports` (gdsfactory10 keeps exact port centres and snaps them when GDS is
    written) and `add_port_layers` (gdsfactory10 has no netlist layer mapping) are
    accepted and dropped by the `@mirrors` wrapper with a
    `GdsfDivergenceWarning`, as are the kfactory mechanics gdsfactory10's store subsumes (`cache`, `drop_params`,
    `overwrite_existing`, `layout_cache`, `debug_names`, `set_name`,
    `set_settings`, `with_module_name`) and the arguments gdsfactory10 records
    elsewhere (`info`, `lvs_equivalent_ports`, `schematic_function`).

    Args:
        _func:  func.
        check_ports: Raise on duplicate port names.
        symbol: [adds] Symbol.
        schematic: [adds] Schematic.
        check_instances: Check instances.
        basename: Basename.
        register_factory: Declare the cell at import (`True`) or at its first call.
        post_process: Functions called on the component before it is stored.
        tags: Tags; `None` is no tags.
        ports: Port names by side, checked against the returned ports.

    gdsfactory9 Args:
        add_port_layers: [removed] gdsfactory10 has no netlist layer mapping; draw port markers with `add_pins` / `create_pin`.
        cache: [removed] the store is the cache.
        debug_names: [removed] gdsfactory10 names a cell <module>.<leaf>, not by its parameters.
        drop_params: [removed] gdsfactory10 keys an artifact by every declared parameter; dropping one would collapse distinct calls onto one artifact.
        info: [removed] set `component.info` in the cell body; gdsfactory10 keeps one place for a cell's info.
        layout_cache: [removed] the store is the cache.
        lvs_equivalent_ports: [removed] gdsfactory10 has no factory registry (kfactory's `kcl.factories`) to record it on.
        overwrite_existing: [removed] the store is the cache.
        schematic_function: [removed] gdsfactory10's schematic is a circuit file (`schematic=`), not a function.
        set_name: [removed] the store names a cell from its artifact; an unnamed cell has no gdsfactory10 meaning.
        set_settings: [removed] the store records every call's parameters as the component's settings.
        snap_ports: [removed] gdsfactory10 keeps exact port centres; snapping happens when GDS is written.
        with_module_name: [removed] gdsfactory10 already qualifies a cell name with its module.

    Returns:
        Result of type `Callable[..., Component] | Callable[[Callable[..., Component]], Callable[..., Component]]`.

    Example:
        ```gdsf
        import gdsfactory as gf

        @gf.cell
        def rect_cell(width: float = 5.0, height: float = 2.0) -> gf.Component:
            c = gf.Component()
            c.add_polygon([(0, 0), (width, 0), (width, height), (0, height)], layer=(1, 0))
            return c

        c = rect_cell(width=8.0)
        c.plot()
        ```
    """
    # Positional-only, as gdsfactory's `_func`: the decorated function.
    func = cast(FunctionType, _func)
    tags = tuple(sorted({str(tag) for tag in tags or ()}))
    post_process = tuple(post_process or ())
    ports_definition = (
        None if ports is None else {side: list(names) for side, names in ports.items()}
    )
    if schematic is not None:
        # This reference is persisted in the circuit, not just opened locally.
        schematic = os.fspath(schematic).replace(os.sep, "/")
    if func is None:
        return lambda inner: cell(
            inner,
            check_ports=check_ports,
            post_process=post_process,
            ports=ports_definition,
            symbol=symbol,
            schematic=schematic,
            check_instances=check_instances,
            basename=basename,
            register_factory=register_factory,
            tags=tags,
        )
    name = f"{func.__module__}.{basename or func.__qualname__}"
    signature = _factory_signature(func, name)
    source_file = _source_file(func)
    code_hash, code_state = _declare_code(func, source_file)
    param_specs = _param_specs(signature)
    try:
        source_line = _source_line(func)
    except (AttributeError, TypeError):
        source_line = 0

    source_decl = (_relative_source(source_file), source_line) if source_file else None
    declared_stores: set[str] = set()

    def _ensure_declared(session: _gdsf.Session) -> None:
        path = session.path
        if path in declared_stores:
            return
        session.declare(
            name,
            "cell",
            code_hash,
            param_specs,
            source_decl,
            symbol,
            list(tags),
        )
        declared_stores.add(path)

    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> _gdsf.Component:
        _refuse_if_stale(wrapper, func, name)
        bound = signature.bind(*args, **kwargs)
        _caller_names(bound, set(bound.arguments), signature, func.__module__)
        bound.apply_defaults()
        # A default that is a factory call (gdsfactory's `component=coupler()`)
        # is resolved here, never at import: a component built before the store
        # exists has no definition reference, so its content address would
        # depend on the store's state. Resolving it before the parameters are
        # recorded also means the recorded default is the real realization.
        #
        # Resolve it under this cell's module too: the factory call may name a
        # sibling by leaf name, and the caller's module is what tells that
        # sibling from the SDK library's.  Without it the
        # lookup falls back to importing every mirrored module, and a sibling
        # then looks ambiguous.
        #
        previous_module = _gdsf.set_cell_module(func.__module__)
        try:
            for parameter, value in list(bound.arguments.items()):
                if isinstance(value, _Default):
                    bound.arguments[parameter] = value.resolve()
        finally:
            _gdsf.set_cell_module(previous_module)
        # A reference parameter may arrive as a boundary-form dict (from
        # `realize`), so turn it back into its object before calling.
        parameter_types = {spec[0]: spec[1] for spec in param_specs}
        for parameter, value in list(bound.arguments.items()):
            # Structured and unconstrained arguments are literal Python data.
            # Serialized arguments are decoded at the realization boundary.
            if parameter_types.get(parameter) in ("map", "sequence", "any"):
                continue
            # Rehydration rebuilds plain sequences, erasing DBU tags before
            # the parameter encoder can reject them.
            if isinstance(value, (list, tuple, dict)):
                _check_sequence_units(value, recursive=True)
            bound.arguments[parameter] = _rehydrate(value)
        _canonical_arguments(bound, param_specs)
        _refuse_stale_arguments(bound, name)
        params = [(key, _param(value)) for key, value in bound.arguments.items()]
        from gdsfactory._context import context_id, enter, leave

        # The build's context is entered once, by the outermost wrapper of a
        # build, and never reassigned inside it: a library
        # cell called from a foundry project resolves that project's names and
        # routes to that library's store.
        token = enter(func.__module__)
        try:
            session = _store()
            _ensure_declared(session)
            # The build's context, not the declaring module's: nothing escapes the
            # context inside a build, so a library cell
            # called from a foundry project is realized and keyed in that project's
            # process. `context_id()` is the entered build's module's process.
            context = context_id()

            def lookup() -> tuple[Component, int] | None:
                # A lookup, not a re-keying: the stored artifact whose recorded
                # inputs are this process's revisions, or none. Nothing is called
                # and nothing is written.
                if _observed:
                    _recheck_observed(session)
                loaded = session.lookup(name, code_hash, params, context)
                if loaded is None and _observe(
                    session, name, params, source_file, context
                ):
                    loaded = session.lookup(name, code_hash, params, context)
                return None if loaded is None else (loaded, loaded.key)

            built = False

            def run(consumed: _Consumed) -> tuple[Component, int]:
                nonlocal built
                built = True
                # The **innermost** cell of the build is the caller:
                # a leaf name resolves to the candidate closest to the module writing
                # it, which is what lets the SDK's own body find the SDK's own cells.
                # Making it the build's *origin* instead was measured and rejected:
                # a foundry project's own `rectangle` then shadows the SDK's, and the
                # SDK's calls fail on its signature.
                #
                previous_module = _gdsf.set_cell_module(func.__module__)
                try:
                    component = func(**bound.arguments)
                finally:
                    _gdsf.set_cell_module(previous_module)
                if not isinstance(component, Component):
                    raise TypeError(
                        f"cell {name!r} must return a Component, got {type(component).__name__}"
                    )
                # A wrapper may simply return another factory's result. Never
                # rename or post-process the child's published realization.
                if component.key:
                    component = component.copy()
                component.factory_name = name
                # A plain `add_ref` placed off grid is baked to the grid when
                # the cell returns (issue #29). A reference
                # placed exactly on purpose (`add_ref_off_grid`, or a `connect`
                # to an exact port) stays live and keeps the component off
                # grid; the store and the writer bake it.
                if component.has_settled_off_grid_placements:
                    component.flatten_to_grid(keep_exact=True)
                # Every explicitly named reference carries an instance label,
                # gdsfactory's `add_instance_label` (a deliberate divergence:
                # gdsfactory labels only `from_yaml`'s instances). Before the
                # post-process functions, so they see the labels.
                _label_named_instances(component)
                # gdsfactory's post-build order: check the ports, run the
                # post-process functions, check the declared ports. All of it
                # before staging, so the stored artifact is the processed
                # component.
                if check_ports:
                    _check_duplicate_ports(component)
                for function in post_process:
                    function(component)
                if ports_definition is not None:
                    _check_ports_definition(component, ports_definition, check_ports)
                # A recorded net whose ends a later move separated is a warning at
                # construction, never an error: the recorded
                # netlist is the source, and geometric coincidence only a check.
                stale = component.stale_circuit_nets()
                if stale:
                    warnings.warn(
                        f"cell {name!r} connected then moved: net(s) no longer meet "
                        f"({', '.join(stale)}); the recorded circuit keeps them",
                        stacklevel=3,
                    )
                # The store adds what the cell places and the profiles its ports
                # sit on to what its nested calls returned, and keys the artifact
                # by all of it.
                if schematic is not None:
                    component.set_circuit_derived_from(schematic)
                key = session.stage(
                    name, code_hash, params, component, consumed, context
                )
                # Name it here too, not only on the path below: a cell built
                # **inside** another build reaches this branch, and without its
                # settings-bearing name two children of one factory at the same place
                # derive the same instance name and the netlist silently keeps one
                # (the internal deferred-decisions log entry 19).
                #
                component.display_name = session.display_name(key)
                return component, key

            component, key = _build(session, lookup, run, name, code_hash)
        finally:
            leave(token)
        # Hits are already complete and read-only. Seal a new value only
        # after installing its settings and provenance.
        if built:
            component.display_name = session.display_name(key)
            component.store_path = session.path
            component.reference = {
                "kind": "cell",
                "definition": name,
                "params": dict(params),
            }
            component.revision = code_hash
            component._set_settings(params)
            component.key = key
        _consume(key)
        if _progress.enabled:
            _completed_cell(name, built)
        return component

    wrapper.cell_name = name
    wrapper.code_hash = code_hash
    wrapper._gdsf_generation = _next_generation()
    wrapper._gdsf_spec = getattr(sys.modules.get(func.__module__), "__spec__", None)
    wrapper._gdsf_code = code_state
    wrapper.symbol = symbol
    wrapper.schematic = schematic
    wrapper.tags = tags
    # Kept so `kcl.metadata_for` can re-declare with the tags it extracts.
    wrapper._gdsf_param_specs = param_specs
    wrapper._gdsf_source = None

    _gdsf.register_factory("cell", name, wrapper)
    # Declare the factory now, when the module is imported:
    # the revision is what every call resolves against, and the store records
    # it without running the body.
    source = source_decl
    wrapper._gdsf_source = source
    # `register_factory=False` (gdsfactory: keep it out of the factory
    # registry) only defers the declaration to the first call: the store
    # must know a cell to build it.
    if register_factory:
        _ensure_declared(_store())
    return wrapper


_SIDES = {0: "right", 1: "top", 2: "left", 3: "bottom"}


def _takes_a_cell(annotation: object) -> bool:
    """Whether a parameter's annotation admits a cell spec (a name or factory)."""
    import typing

    if isinstance(annotation, str):
        return "Component" in annotation
    if annotation is Component:
        return True
    if typing.get_origin(annotation) is Callable or str(annotation).startswith(
        "collections.abc.Callable"
    ):
        arguments = typing.get_args(annotation)
        return bool(arguments) and arguments[-1] is Component
    return any(_takes_a_cell(argument) for argument in typing.get_args(annotation))


def _caller_names(
    bound: inspect.BoundArguments,
    explicit: set[str],
    signature: inspect.Signature,
    module: str | None,
) -> None:
    """Resolve the short cell names a project cell passes into an SDK cell.

    A name the caller writes is resolved where it was written: closest to the
    calling cell, as any name that cell writes itself. Inside the SDK cell's
    body it would resolve closest to the SDK instead, and silently pick the
    SDK's cell over the project's own. Only explicit arguments to cell-spec
    parameters are affected, a dict spec's `component`/`function` name included;
    defaults and the names an SDK body writes keep resolving next to the SDK. A
    name that resolves to the SDK is left as is; one that resolves to the project
    is passed as the project's factory.
    """
    from gdsfactory._context import _BUILD

    if _BUILD.get() is None:  # not inside a project cell's body
        return
    caller = _gdsf.cell_module()
    if not caller or caller.split(".")[0] == "gdsfactory":
        return
    if not module or module.split(".")[0] != "gdsfactory":
        return
    from gdsfactory.pdk import _resolve_factory

    def qualify(value: object) -> object:
        if isinstance(value, Mapping):
            # A dict spec names its cell under `component`/`function`; the
            # entries under `settings` are that cell's parameters, not names.
            named = dict(value)
            for key in ("component", "function"):
                if key in named:
                    named[key] = qualify(named[key])
            return named
        if not isinstance(value, str) or not value or "." in value:
            return value
        try:
            factory = _resolve_factory(value)
        except ValueError:
            return value
        # The project's factory itself, so the name a cell records is unchanged.
        owner = getattr(factory, "__module__", None) or ""
        return value if owner.split(".")[0] == "gdsfactory" else factory

    for parameter in explicit:
        spec = signature.parameters.get(parameter)
        if spec is None or not _takes_a_cell(spec.annotation):
            continue
        value = bound.arguments[parameter]
        if isinstance(value, (list, tuple)):
            bound.arguments[parameter] = type(value)(qualify(v) for v in value)
        else:
            bound.arguments[parameter] = qualify(value)


def _check_duplicate_ports(component: Component) -> None:
    counts: dict[str | None, int] = {}
    for port in component.ports:
        counts[port.name] = counts.get(port.name, 0) + 1
    duplicates = [(name, n) for name, n in counts.items() if n > 1]
    if duplicates:
        raise ValueError(
            "Found duplicate port names: "
            + ", ".join(f"{name}: {n}" for name, n in duplicates)
            + " If this intentional, please pass `check_ports=False` to the @cell decorator"
        )


def _side(port: _gdsf.Port) -> str:
    return _SIDES[round((port.orientation or 0) / 90) % 4]


def _check_ports_definition(
    component: Component, definition: dict[str, list[str]], by_side: bool
) -> None:
    """gdsfactory9's `ports=` check: the count, then each name on its side
    (`check_ports`) or among all declared names."""
    received: dict[str, list[str]] = {}
    for port in component.ports:
        received.setdefault(_side(port), []).append(port.name)
    message = (
        "The `@cell` decorator defines ports, but they do not match the extracted"
        f" ports. Declared ports: {definition}, Received ports: {received}"
    )
    if len(component.ports) != sum(len(names) for names in definition.values()):
        raise ValueError(message)
    if by_side:
        if any(
            port.name not in definition.get(_side(port), []) for port in component.ports
        ):
            raise ValueError(message)
    else:
        declared = [name for names in definition.values() for name in names]
        if any(port.name not in declared for port in component.ports):
            raise ValueError(
                "The `@cell` decorator defines ports, but they do not match the"
                f" extracted ports. Declared ports: {declared}, Received ports:"
                f" {[p.name for p in component.ports]}"
            )


class _LazySchematicCell:
    """gdsfactory9's `schematic_cell`; gdsfactory10 cannot realize a Python `Schematic`
    into a component, so a `@schematic_cell` factory must return a component
    (it is `gdsfactory.cell` marked `is_gf_schematic_cell`)."""

    @staticmethod
    def _decorate(func: _Factory, **kwargs: Unpack[_CellOptions]) -> _SchematicCell:
        wrapped = cast(_SchematicCell, cell(func, **kwargs))
        wrapped.is_gf_schematic_cell = True
        return wrapped

    @overload
    def __call__(self, func: _Factory, /) -> _SchematicCell: ...
    @overload
    def __call__(
        self, **kwargs: Unpack[_CellOptions]
    ) -> Callable[[_Factory], _SchematicCell]: ...
    def __call__(
        self, *args: _Factory, **kwargs: Unpack[_CellOptions]
    ) -> _SchematicCell | Callable[[_Factory], _SchematicCell]:
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return self._decorate(args[0])
        # The decorator form forwards its arguments to `cell` (they were
        # dropped before, so `@vcell(basename=...)` kept the function's name).
        return lambda func: self._decorate(func, **kwargs)


schematic_cell = _LazySchematicCell()
"""gdsfactory's `schematic_cell`, forwarding to `gdsfactory.cell`."""


class _LazyVcell:
    """gdsfactory9's `vcell`; gdsfactory10 has no virtual references, so it is `cell`
    under another name (referencing it places a real instance), with a
    `GdsfDivergenceWarning` saying to use `@gf.cell`."""

    @staticmethod
    def _decorate(func: _Factory, **kwargs: Unpack[_CellOptions]) -> _Cell:
        warnings.warn(
            "gdsfactory10 has no virtual cells; `vcell` is `cell`, use `@gf.cell`",
            GdsfDivergenceWarning,
            stacklevel=3,
        )
        return cell(func, **kwargs)

    @overload
    def __call__(self, func: _Factory, /) -> _Cell: ...
    @overload
    def __call__(
        self, **kwargs: Unpack[_CellOptions]
    ) -> Callable[[_Factory], _Cell]: ...
    def __call__(
        self, *args: _Factory, **kwargs: Unpack[_CellOptions]
    ) -> _Cell | Callable[[_Factory], _Cell]:
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return self._decorate(args[0])
        # The decorator form forwards its arguments to `cell` (they were
        # dropped before, so `@vcell(basename=...)` kept the function's name).
        return lambda func: self._decorate(func, **kwargs)


vcell = _LazyVcell()
"""gdsfactory's `vcell`, forwarding to `gdsfactory.cell`."""


_INSTANCES_LABELLED: "weakref.WeakSet[Component]"
"""Components whose instance labels are already settled (by `from_yaml`'s
`label_instance_function`), so a cell returning one adds none of its own."""


def _mark_instances_labelled(component: Component) -> None:
    """Record that `component`'s instance labels are settled."""
    _INSTANCES_LABELLED.add(component)


def _label_named_instances(component: Component) -> None:
    """Label every explicitly named reference of `component`.

    gdsfactory9's `add_instance_label` default: the reference's name, at its
    centre, on `LABEL_INSTANCE`. A reference whose name is derived
    (`<leaf>_<x>_<y>`) is unnamed and gets no label. A label with the same text
    already on that layer is not added twice.
    """
    if component in _INSTANCES_LABELLED:
        return
    named = [inst for inst in component.insts if inst.explicit_name is not None]
    if not named:
        return
    from gdsfactory.add_pins import _instance_label_layer, add_instance_label

    layer = _instance_label_layer()
    present = {
        text
        for text, _, _, *label_layer in component.labels()
        if tuple(label_layer) == tuple(layer)
    }
    for inst in named:
        if inst.explicit_name in present:
            continue
        add_instance_label(
            component, inst, layer=layer, instance_name=inst.explicit_name
        )


_INSTANCES_LABELLED = weakref.WeakSet()
