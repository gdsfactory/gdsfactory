"""`@xsection`: a cross-section factory declared in the store."""

from __future__ import annotations

import functools
import sys
from types import FunctionType
from typing import TYPE_CHECKING, Annotated, Protocol, cast, overload

from gdsfactory import _gdsf
from gdsfactory._context import _BUILD, context_id, enter, leave
from gdsfactory._fingerprints import (
    _declare_code,
    _next_generation,
    _refuse_if_stale,
    _source_file,
    _source_line,
)
from gdsfactory._gdsf import CrossSection
from gdsfactory._migration import MirrorAdded, mirrors
from gdsfactory._params import (
    _argument_plan,
    _bind_fast,
    _call_params,
    _canonical_arguments,
    _factory_signature,
    _fast_default_call,
    _param,
    _param_specs,
    _refuse_stale_arguments,
    _require_defaults,
)
from gdsfactory._session import (
    _build,
    _consume,
    _Consumed,
    _observe,
    _observed,
    _recheck_observed,
    _relative_source,
    _store,
)
from gdsfactory._validate import _compile_checks

if TYPE_CHECKING:
    from typing import Callable


class _BoundArguments:
    __slots__ = ("arguments",)

    def __init__(self, arguments: dict[str, object]) -> None:
        self.arguments = arguments


class _ProfileFactory[**P](Protocol):
    __name__: str
    cross_section_name: str
    code_hash: int

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> CrossSection: ...


@overload
def xsection[**P](
    func: Callable[P, CrossSection],
    *,
    name: Annotated[str | None, MirrorAdded] = None,
    **legacy: object,
) -> _ProfileFactory[P]: ...


@overload
def xsection[**P](
    func: None = None,
    *,
    name: Annotated[str | None, MirrorAdded] = None,
    **legacy: object,
) -> Callable[[Callable[P, CrossSection]], _ProfileFactory[P]]: ...


@mirrors(
    "gdsfactory.cross_section.utils.xsection",
    removed={
        "xs_container": "the store is the registry, not an in-process dict",
        "xs_default_mapping": "the store is the registry, not an in-process dict",
    },
    adds=("name",),
)
def xsection(
    func: Callable[..., CrossSection] | None = None,
    *,
    name: Annotated[str | None, MirrorAdded] = None,
) -> _ProfileFactory | Callable[[Callable[..., CrossSection]], _ProfileFactory]:
    """Declare a cross-section factory.

    Use `@gdsfactory.xsection` on a function that returns a `gdsfactory.CrossSection`.
    The function may take parameters (for example `width`), so a component can
    reuse a named profile at the width it needs:

        import gdsfactory as gf

        @gf.xsection
        def strip(width=0.5):
            return gf.CrossSection("strip", [((1, 0), -width / 2, width / 2)])

        gf.extrude(component, strip(width=0.3), points)

    The factory is a **definition** and a call returns a profile **realization**
    of it at the call's parameters. The decorator registers the
    factory's schema and its default profile at import; each call records its
    own profile, so every width used is in the store.

    Args:
        func: Func.
        name: [adds] Optional component or cell name.

    gdsfactory9 Args:
        xs_container: [removed] the store is the registry, not an in-process dict.

    Returns:
        Result of type `Callable[..., CrossSection]`.

    Example:
        ```gdsf
        import gdsfactory as gf

        import gdsfactory as gf

        @gf.xsection
        def custom_strip(width: float = 0.5):
            return gf.CrossSection("custom_strip", [((1, 0), -width / 2, width / 2)], domain="optical")

        xs = custom_strip(width=0.6)
        c = gf.components.straight(length=10, cross_section=xs)
        c.plot()
        ```
    """
    if func is None:
        return lambda inner: xsection(inner, name=name)
    func = cast(FunctionType, func)
    qualified = name or f"{func.__module__}.{func.__qualname__}"
    # gdsfactory's presets (`gf.cross_section.strip`) return a profile named
    # after the function, as gdsfactory names them; any other factory names its
    # profile by the qualified name, the key the store and its readers use.
    preset = func.__module__.startswith("gdsfactory.cross_section.") and (
        name is None or name == f"{func.__module__}.{func.__qualname__}"
    )
    mirrored = getattr(func, "__gdsf_mirrors__", None)
    if mirrored is not None and hasattr(func, "__wrapped__"):
        # `@xsection` over `@mirrors` (the library presets): the store wrapper
        # goes inside, the `@mirrors` keyword screen stays outside, so a
        # gdsfactory9 argument gdsfactory10 does not carry is warned about and dropped
        # before the call is bound to the declared schema. The outer wrapper is
        # the registered factory, so `cross_sections[...]` is the module's object.
        inner = xsection(func.__wrapped__, name=qualified)
        outer = mirrors(
            mirrored["path"],
            alternative=mirrored["alternative"],
            pending=mirrored["pending"],
            removed=mirrored["removed"],
            review=mirrored["review"],
            type_divergence=mirrored["type_divergence"],
            adds=mirrored["adds"],
        )(inner)
        _gdsf.register_factory("xsection", qualified, outer)
        return cast(_ProfileFactory, outer)
    signature = _factory_signature(func, qualified)
    source_file = _source_file(func)
    code_hash, code_state = _declare_code(func, source_file)
    concrete, check = _compile_checks(signature, qualified, factory=True)
    param_specs = _param_specs(concrete)
    argument_plan = _argument_plan(signature, param_specs)
    param_types = {spec[0]: spec[1] for spec in param_specs}
    param_defaults = {spec[0]: spec[3] for spec in param_specs}
    fast_params, fast_arguments = _fast_default_call(argument_plan, check)
    if fast_arguments is not None:
        fast_params, fast_sources = _call_params(_BoundArguments(fast_arguments))
        if fast_sources is not None or argument_plan.posonly_count:
            fast_params = fast_arguments = None
    fast_reference = None
    fast_display_name = None
    if fast_arguments is not None:
        fast_reference_params = {
            name: _param(value) for name, value in fast_arguments.items()
        }
        fast_reference = {
            "kind": "cross_section",
            "definition": qualified,
            "params": fast_reference_params,
        }
        if preset:
            explicit = fast_arguments.get("name")
            fast_display_name = (
                explicit if isinstance(explicit, str) and explicit else func.__name__
            )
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
        session.declare(qualified, "xsection", code_hash, param_specs, source_decl)
        declared_stores.add(path)

    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> _gdsf.CrossSection:
        _refuse_if_stale(wrapper, func, qualified)
        positional_call: tuple[tuple[object, ...], dict[str, object]] | None = None
        if not args and not kwargs and fast_params is not None:
            params = fast_params
            sources = None
            call_arguments = fast_arguments
            bound = None
        else:
            arguments = (
                _bind_fast(argument_plan, args, kwargs)
                if not argument_plan.posonly_count
                else None
            )
            if arguments is None:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                positional_call = (bound.args, bound.kwargs)
            else:
                bound = _BoundArguments(arguments)
            if check is not None:
                check(bound.arguments)
            _canonical_arguments(bound, param_specs, param_types, param_defaults)
            _refuse_stale_arguments(bound, qualified)
            params, sources = _call_params(bound)
            call_arguments = bound.arguments

        # The build's context is entered once, by the outermost wrapper of a
        # build; a nested profile inherits it, so its calls
        # carry the same process and library store.
        token = None if _BUILD.get() is not None else enter(func.__module__)
        try:
            session = _store()
            _ensure_declared(session)
            # The build's context, not the declaring module's: nothing escapes the
            # context inside a build, so a library cell
            # called from a foundry project is realized and keyed in that project's
            # process. `context_id()` is the entered build's module's process.
            context = context_id(session)

            def lookup() -> tuple[_gdsf.CrossSection, int] | None:
                if _observed:
                    _recheck_observed(session)
                found = session.lookup_cross_section(
                    qualified, code_hash, params, context
                )
                if found is None and _observe(
                    session, qualified, params, source_file, context
                ):
                    found = session.lookup_cross_section(
                        qualified, code_hash, params, context
                    )
                return found

            def run(consumed: _Consumed) -> tuple[_gdsf.CrossSection, int]:
                if positional_call is None:
                    profile = func(**call_arguments)
                else:
                    profile = func(*positional_call[0], **positional_call[1])
                if not isinstance(profile, CrossSection):
                    raise TypeError(
                        f"cross_section {qualified!r} must return a CrossSection, "
                        f"got {type(profile).__name__}"
                    )
                return profile, session.stage_cross_section(
                    qualified, code_hash, params, profile, consumed, context
                )

            profile, key = _build(
                session, lookup, run, qualified, code_hash, sources=sources
            )
        finally:
            if token is not None:
                leave(token)
        if bound is None:
            display_name = fast_display_name if preset else qualified
            reference = fast_reference
        else:
            display_name = qualified
            if preset:
                # The qualified name stays the store key and the reference's
                # definition; the profile is `strip`, or the call's own `name=`.
                explicit = call_arguments.get("name")
                display_name = (
                    explicit
                    if isinstance(explicit, str) and explicit
                    else func.__name__
                )
            reference = {
                "kind": "cross_section",
                "definition": qualified,
                "params": {
                    name: _param(value) for name, value in call_arguments.items()
                },
            }
        result = profile._published(display_name, reference, code_hash, key)
        _consume(key)
        return result

    wrapper.cross_section_name = qualified
    wrapper.code_hash = code_hash
    wrapper._gdsf_generation = _next_generation()
    wrapper._gdsf_spec = getattr(sys.modules.get(func.__module__), "__spec__", None)
    wrapper._gdsf_code = code_state
    _gdsf.register_factory("xsection", qualified, wrapper)
    if (session := _gdsf.current_session()) is not None:
        _ensure_declared(session)
    else:
        _gdsf.Session._register_declaration(
            qualified, "xsection", code_hash, param_specs, source_decl
        )
    # Every parameter must have a default: the declared-default call is what an
    # on-demand realization uses. Nothing is realized here.
    _require_defaults(signature, "xsection", qualified)
    return cast(_ProfileFactory, wrapper)
