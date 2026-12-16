"""`@xsection`: a cross-section factory declared in the store."""

from __future__ import annotations

import functools
import inspect
import sys
from types import FunctionType
from typing import TYPE_CHECKING, Annotated, Protocol, cast, overload

from gdsfactory import _gdsf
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
    _canonical_arguments,
    _param,
    _param_specs,
    _refuse_stale_arguments,
    _require_defaults,
)
from gdsfactory._session import (
    _build,
    _consume,
    _observe,
    _observed,
    _recheck_observed,
    _relative_source,
    _store,
)

if TYPE_CHECKING:
    from typing import Callable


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
    signature = inspect.signature(func)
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
        session.declare(qualified, "xsection", code_hash, param_specs, source_decl)
        declared_stores.add(path)

    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> _gdsf.CrossSection:
        _refuse_if_stale(wrapper, func, qualified)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        _canonical_arguments(bound, param_specs)
        _refuse_stale_arguments(bound, qualified)
        params = []
        for parameter_name, value in bound.arguments.items():
            if signature.parameters[parameter_name].kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                # A `*args`/`**kwargs` bag is **not a parameter**: it is not in
                # the declared schema (`_param_specs` skips it), gdsfactory10 warns that
                # it is unhonored, and recording it keyed the artifact by a bag
                # the declared parameters do not mention — so the layout lookup
                # that filters a call to the declared set
                # missed an artifact the publish had just written *with* the bag.
                continue
            params.append((parameter_name, _param(value)))
        from gdsfactory._context import context_id, enter, leave

        # The build's context is entered once, by the outermost wrapper of a
        # build; a nested profile inherits it, so its calls
        # carry the same process and library store.
        token = enter(func.__module__)
        try:
            session = _store()
            _ensure_declared(session)
            # The build's context, not the declaring module's: nothing escapes the
            # context inside a build, so a library cell
            # called from a foundry project is realized and keyed in that project's
            # process. `context_id()` is the entered build's module's process.
            context = context_id()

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

            def run(consumed: list[int]) -> tuple[_gdsf.CrossSection, int]:
                profile = func(*bound.args, **bound.kwargs)
                if not isinstance(profile, CrossSection):
                    raise TypeError(
                        f"cross_section {qualified!r} must return a CrossSection, "
                        f"got {type(profile).__name__}"
                    )
                profile.name = qualified
                return profile, session.stage_cross_section(
                    qualified, code_hash, params, profile, consumed, context
                )

            profile, key = _build(session, lookup, run)
        finally:
            leave(token)
        if preset:
            # The qualified name stays the store key and the reference's
            # definition; the profile is `strip`, or the call's own `name=`.
            explicit = bound.arguments.get("name")
            profile.name = (
                explicit if isinstance(explicit, str) and explicit else func.__name__
            )
        profile.reference = {
            "kind": "cross_section",
            "definition": qualified,
            "params": {name: _param(value) for name, value in bound.arguments.items()},
        }
        profile.revision = code_hash
        _consume(key)
        return profile

    wrapper.cross_section_name = qualified
    wrapper.code_hash = code_hash
    wrapper._gdsf_generation = _next_generation()
    wrapper._gdsf_spec = getattr(sys.modules.get(func.__module__), "__spec__", None)
    wrapper._gdsf_code = code_state
    _gdsf.register_factory("xsection", qualified, wrapper)
    # Declare the factory at import - except gdsfactory10's own library
    # profiles imported with `gdsfactory` itself, before any store is open:
    # opening the default store resolves the project's library, which may
    # import a module that imports `gdsfactory`, still half-initialized. Those
    # are declared by their first call (the wrapper's `_ensure_declared`).
    if not (
        func.__module__.startswith("gdsfactory.") and _gdsf.current_session() is None
    ):
        _ensure_declared(_store())
    # Every parameter must have a default: the declared-default call is what an
    # on-demand realization uses. Nothing is realized here.
    _require_defaults(signature, "xsection", qualified)
    return cast(_ProfileFactory, wrapper)
